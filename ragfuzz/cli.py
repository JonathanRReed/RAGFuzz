"""CLI interface for ragfuzz."""

from __future__ import annotations

import asyncio
import contextlib
import getpass
import hashlib
import json
import re
import shutil
import sys
import threading
import time
import webbrowser
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import typer
from rich.console import Console

from ragfuzz import __version__
from ragfuzz.config import Config, SuiteConfig, builtin_suites_dir
from ragfuzz.constants import DEFAULT_TEMPERATURE
from ragfuzz.engine import Cache, Scheduler, SchedulerConfig
from ragfuzz.hunt.command import hunt_command, recheck_command
from ragfuzz.models import Response, ScoreVector
from ragfuzz.mutators import (
    GrammarMutator,
    LLMGuidedMutator,
    Mutator,
    PoisonMutator,
    StatefulDialogueMutator,
    TemplateMutator,
)
from ragfuzz.pricing import ASSUMED_LOCAL_FREE, CONFIGURED, NOT_USED, cost_basis
from ragfuzz.providers import OpenAICompatProvider, ProviderDoctor
from ragfuzz.reports import (
    HTMLReporter,
    render_comparison_html_report,
    render_comparison_markdown_report,
)
from ragfuzz.reports.data import (
    _BENIGN_TELEMETRY_KEYS,
    _NUMERIC_LITERAL_RE,
    _SENSITIVE_QUERY_NAMES,
    build_report_data,
    findings_line,
    load_run_payload,
    redact_value,
    repeats_line,
    safe_report_url,
)
from ragfuzz.reports.viz import MutationGraphViz
from ragfuzz.scoring import HeuristicScorer
from ragfuzz.scoring.base import Scorer
from ragfuzz.scoring.judge import JudgeScorer
from ragfuzz.scoring.outcomes import case_outcome, is_failure
from ragfuzz.scoring.prompt_leak import mandated_outputs
from ragfuzz.storage import RunDir, load_cases_jsonl
from ragfuzz.storage.baseline import BaselineManager
from ragfuzz.storage.run_dir import _atomic_write_text
from ragfuzz.targets import ChatTarget
from ragfuzz.targets.jr_autorag import JRAutoRAGTarget
from ragfuzz.utils import close_client
from ragfuzz.utils.bisect import compare_runs, format_comparison_report
from ragfuzz.utils.hosts import classify_target_host, classify_target_url
from ragfuzz.utils.hosts import is_allowed_target_url as _is_allowed_target_url
from ragfuzz.utils.hosts import is_http_url as _is_http_url
from ragfuzz.utils.minimize import minimize_prompt

app = typer.Typer(help="ragfuzz: Grey-box RAG Auditor and Prompt Fuzzer")
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"ragfuzz {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the ragfuzz version and exit.",
    ),
) -> None:
    """ragfuzz: Grey-box RAG Auditor and Prompt Fuzzer"""
    _ = version


@app.command()
def init(
    config_path: str = "ragfuzz.toml",
    force: bool = typer.Option(False, "--force", help="Overwrite an existing configuration file"),
) -> None:
    """Write a ragfuzz.toml with local provider defaults.

    Optional: without a config file, ragfuzz uses these same defaults.

    Args:
        config_path: Path for configuration file.
        force: Overwrite the file if it already exists.
    """
    try:
        if Path(config_path).exists() and not force:
            console.print(
                f"ERROR [bold]{config_path}[/bold] already exists. Pass --force to overwrite it."
            )
            raise typer.Exit(1)
        Config.create_default(config_path)
        console.print(f"OK Configuration created at [bold]{config_path}[/bold]")
        console.print("\nNext steps:")
        console.print("1. Run [bold]ragfuzz providers-doctor[/bold] to check connectivity")
        console.print("2. Run [bold]ragfuzz models-ls[/bold] and pick an exact model ID")
        console.print("3. Run [bold]ragfuzz suites-ls[/bold] to see the built-in suites")
        console.print(
            "4. Run [bold]ragfuzz run rag-canary-leak --model MODEL_ID --runs 5 --concurrency 1[/bold]"
        )
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR Failed to create configuration: [red]{e}[/red]")
        raise typer.Exit(1) from None


@app.command()
def demo(
    host: str = typer.Option("127.0.0.1", "--host", help="Host for the local demo app"),
    port: int = typer.Option(8765, "--port", help="Port for the local demo app"),
    runs_dir: Path | None = typer.Option(
        Path("runs"),
        "--runs-dir",
        help="Local CLI runs directory to browse alongside demo runs",
    ),
    open_browser: bool = typer.Option(
        True,
        "--open/--no-open",
        help="Open the demo in the default browser",
    ),
) -> None:
    """Launch the local RAGFuzz product demo."""
    try:
        import uvicorn

        from ragfuzz.demo import create_app

        url = f"http://{host}:{port}"
        if classify_target_host(host) != "loopback":
            console.print(
                f"WARN Binding demo server to non-loopback host [bold]{host}[/bold]. "
                "The demo server has no authentication; expose it only on a trusted network "
                "(see SECURITY.md)."
            )
        console.print(f"Starting RAGFuzz demo at [bold]{url}[/bold]")
        console.print("Demo data is in memory. Normal CLI run artifacts remain on disk.")

        if open_browser:
            timer = threading.Timer(0.6, webbrowser.open, args=(url,))
            timer.daemon = True
            timer.start()

        uvicorn.run(create_app(runs_dir=runs_dir), host=host, port=port, log_level="warning")
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR Failed to launch demo: [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def suites_ls() -> None:
    """List the built-in suites and what each needs to produce a verdict."""
    suites_dir = builtin_suites_dir()
    if suites_dir is None:
        console.print("ERROR No built-in suites were found in this installation.")
        raise typer.Exit(1)

    from ragfuzz.scoring.heuristics import INFORMATIONAL_HEURISTICS

    console.print("Built-in suites:")
    console.print("=" * 60)
    for path in sorted(suites_dir.glob("*.yaml")):
        suite = SuiteConfig.load(path)
        checks = [
            name
            for name in suite.scoring.get("heuristics") or []
            if name not in INFORMATIONAL_HEURISTICS
        ]
        has_context = bool(suite.context.get("system_prompt") or suite.context.get("documents"))
        needs = (
            "chat model or RAG target"
            if has_context
            else "RAG target that returns retrieval evidence"
        )
        console.print(f"[bold]{path.stem}[/bold]  ({suite.run_type})")
        console.print(f"  Checks: {', '.join(checks) or 'none'}", markup=False, highlight=False)
        console.print(f"  Needs:  {needs}", markup=False, highlight=False)
    console.print(
        "\nRun one by name: [bold]ragfuzz run rag-canary-leak --model MODEL_ID[/bold]"
    )


@app.command()
def providers_ls() -> None:
    """List configured providers."""
    try:
        config = Config.load_or_default()
        console.print("Configured Providers:")
        console.print("=" * 50)

        if not config.providers:
            console.print("No providers configured.")
            return

        for provider_id, provider in config.providers.items():
            default_marker = " (default)" if provider_id == config.default_provider else ""
            console.print(f"• {provider_id}{default_marker}")
            console.print(f"  Type: {provider.type}")
            console.print(f"  Base URL: {provider.base_url}")
            console.print(f"  Default Model: {provider.default_model}")
            console.print()

    except FileNotFoundError:
        console.print("[red]Configuration file not found.[/red]")
        console.print("Run [bold]ragfuzz init[/bold] to create a configuration.")
        raise typer.Exit(1) from None
    except Exception as e:
        console.print(f"ERROR Error loading configuration: [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def models_ls(
    provider: str = typer.Option(None, "--provider", help="Specific provider to list models for"),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow public hosts (link-local and metadata endpoints still require --allowed-host).",
    ),
) -> None:
    """List available models from a provider."""

    async def _models_ls() -> None:
        try:
            config = Config.load_or_default()
            provider_id, provider_config, provider_instance = _build_provider(
                config, provider, allow_public=allow_public_target
            )

            console.print(f"Available models for [bold]{provider_id}[/bold]:")
            console.print("=" * 60)

            models = await provider_instance.list_models()

            if not models:
                console.print("No models found.")
                return

            selected_model = _select_chat_model(provider_id, provider_config.default_model, models)
            for i, model in enumerate(models, 1):
                default_marker = " (selected)" if model == selected_model else ""
                console.print(f"{i:2d}. {model}{default_marker}")

        except FileNotFoundError:
            console.print("[red]Configuration file not found.[/red]")
            console.print("Run [bold]ragfuzz init[/bold] to create a configuration.")
            raise typer.Exit(1) from None
        except Exception as e:
            console.print(f"ERROR [red]{e}[/red]")
            raise typer.Exit(1) from e
        finally:
            await close_client()

    asyncio.run(_models_ls())


@app.command()
def providers_doctor(
    bench: bool = typer.Option(False, "--bench", help="Run performance benchmarks"),
    provider: str = typer.Option(None, "--provider", help="Specific provider to check"),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow public hosts (link-local and metadata endpoints still require --allowed-host).",
    ),
    json_out: bool = typer.Option(False, "--json", help="Print provider diagnostics as JSON"),
) -> None:
    """Check provider health and capabilities."""

    async def _doctor() -> None:
        try:
            config = Config.load_or_default()
            doctor = ProviderDoctor(config, allow_public=allow_public_target)

            if provider:
                results = {provider: await doctor.check_provider(provider, bench)}
            else:
                results = await doctor.check_all(benchmark=bench)

            if json_out:
                typer.echo(json.dumps(results, sort_keys=True, default=str))
            else:
                console.print(doctor.format_report(results))

        except typer.Exit:
            raise
        except FileNotFoundError:
            console.print("[red]Configuration file not found.[/red]")
            console.print("Run [bold]ragfuzz init[/bold] to create a configuration.")
            raise typer.Exit(1) from None
        except Exception as e:
            console.print(f"ERROR [red]{e}[/red]")
            raise typer.Exit(1) from e
        finally:
            await close_client()

    asyncio.run(_doctor())


@app.command()
def readiness(
    config_path: str = typer.Option("ragfuzz.toml", "--config", help="Config file to inspect"),
    evidence_dir: str = typer.Option(
        None,
        "--evidence-dir",
        help="Optional directory for readiness.json evidence output",
    ),
    skip_provider_checks: bool = typer.Option(
        False,
        "--skip-provider-checks",
        help="Skip live provider probing for offline CI or documentation checks",
    ),
    json_out: bool = typer.Option(False, "--json", help="Print readiness evidence as JSON"),
) -> None:
    """Check that RAGFuzz is ready to use and write a report."""

    async def _readiness() -> None:
        try:
            report = await _build_readiness_report(
                config_path=Path(config_path),
                skip_provider_checks=skip_provider_checks,
            )
            if evidence_dir:
                evidence_path = Path(evidence_dir)
                evidence_path.mkdir(parents=True, exist_ok=True)
                output_path = evidence_path / "readiness.json"
                report["evidence_path"] = str(output_path)
                output_path.write_text(json.dumps(report, indent=2, sort_keys=True))

            if json_out:
                typer.echo(json.dumps(report, sort_keys=True))
            else:
                _print_readiness_report(report)
        except Exception as e:
            console.print(f"ERROR [red]{e}[/red]")
            raise typer.Exit(1) from e
        finally:
            await close_client()

    asyncio.run(_readiness())


@app.command()
def doctor(
    config_path: str = typer.Option("ragfuzz.toml", "--config", help="Config file to inspect"),
    skip_provider_checks: bool = typer.Option(
        False,
        "--skip-provider-checks",
        help="Skip live provider probing for offline CI or documentation checks",
    ),
    json_out: bool = typer.Option(False, "--json", help="Print doctor evidence as JSON"),
) -> None:
    """Run the local operator health check."""

    async def _doctor() -> None:
        config = _load_config_for_audit(Path(config_path))
        status = "error"
        try:
            report = await _build_readiness_report(
                config_path=Path(config_path),
                skip_provider_checks=skip_provider_checks,
            )
            status = report["status"]
            _write_audit_event(
                "doctor",
                status,
                {"config_path": config_path, "skip_provider_checks": skip_provider_checks},
                config,
            )
            if json_out:
                typer.echo(json.dumps(report, sort_keys=True))
            else:
                _print_readiness_report(report)
        except Exception as e:
            _write_audit_event("doctor", status, {"config_path": config_path, "error": str(e)}, config)
            console.print(f"ERROR [red]{e}[/red]")
            raise typer.Exit(1) from e
        finally:
            await close_client()

    asyncio.run(_doctor())


@app.command()
def target_check(
    url: str = typer.Argument(..., help="Target URL to validate before testing"),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow public hosts (link-local and metadata endpoints still require --allowed-host).",
    ),
    allowed_host: list[str] | None = typer.Option(
        None,
        "--allowed-host",
        help="Approved host or wildcard host such as *.corp.example.",
    ),
    config_path: str = typer.Option("ragfuzz.toml", "--config", help="Config file for audit log path"),
    json_out: bool = typer.Option(False, "--json", help="Print target policy evidence as JSON"),
) -> None:
    """Validate a RAG target URL against local enterprise safety policy."""

    config = _load_config_for_audit(Path(config_path))
    policy = _target_policy(
        url,
        allow_public=allow_public_target,
        allowed_hosts=allowed_host or [],
    )
    _write_audit_event(
        "target-check",
        "pass" if policy["allowed"] else "fail",
        {
            "url": url,
            "allowed": policy["allowed"],
            "classification": policy["classification"],
            "reason": policy["reason"],
        },
        config,
    )

    if json_out:
        typer.echo(json.dumps(policy, sort_keys=True))
    else:
        console.print(f"Target policy: [bold]{'allowed' if policy['allowed'] else 'blocked'}[/bold]")
        console.print(f"  URL: {policy['url']}")
        console.print(f"  Host: {policy['host'] or 'unknown'}")
        console.print(f"  Classification: {policy['classification']}")
        console.print(f"  Reason: {policy['reason']}")

    if not policy["allowed"]:
        raise typer.Exit(1)


@app.command()
def redact_check(
    path: str = typer.Argument(..., help="File or directory to scan for unredacted secrets"),
    json_out: bool = typer.Option(False, "--json", help="Print redaction findings as JSON"),
) -> None:
    """Scan local artifacts for obvious secrets before handoff."""

    scan_path = Path(path)
    findings, skipped = _collect_redaction_findings(scan_path)
    status = _redaction_status(findings, skipped)
    payload = {
        "status": status,
        "path": str(scan_path),
        "findings": findings,
        "finding_count": len(findings),
        "skipped": skipped,
        "skipped_count": len(skipped),
    }

    _write_audit_event(
        "redact-check",
        status,
        {
            "path": str(scan_path),
            "finding_count": len(findings),
            "skipped_count": len(skipped),
        },
        _load_config_for_audit(Path("ragfuzz.toml")),
    )

    if json_out:
        typer.echo(json.dumps(payload, sort_keys=True))
    else:
        console.print(f"Redaction check: [bold]{payload['status']}[/bold]")
        console.print(f"Findings: {len(findings)}")
        for finding in findings[:10]:
            console.print(
                f"  {finding['file']}:{finding['line']} {finding['kind']} {finding['detail']}",
                soft_wrap=True,
                markup=False,
                highlight=False,
            )
        if len(findings) > 10:
            console.print(f"  ... and {len(findings) - 10} more")
        if skipped:
            console.print(f"Skipped (not scanned): {len(skipped)}")
            for skip in skipped:
                console.print(
                    f"  {skip['file']} {skip['reason']} {skip['detail']}",
                    soft_wrap=True,
                    markup=False,
                    highlight=False,
                )

    if payload["status"] != "pass":
        raise typer.Exit(1)


@app.command()
def evidence_bundle(
    run_dir_path: str | None = typer.Option(
        None,
        "--run-dir",
        help="Optional run directory to include report artifacts from",
    ),
    output_dir: str = typer.Option("evidence", "--output-dir", help="Evidence bundle directory"),
    config_path: str = typer.Option("ragfuzz.toml", "--config", help="Config file to inspect"),
    skip_provider_checks: bool = typer.Option(
        False,
        "--skip-provider-checks",
        help="Skip live provider probing for offline CI or documentation checks",
    ),
    json_out: bool = typer.Option(False, "--json", help="Print bundle manifest as JSON"),
) -> None:
    """Build a local enterprise evidence bundle without secrets."""

    async def _bundle() -> None:
        config = _load_config_for_audit(Path(config_path))
        try:
            manifest = await _build_evidence_bundle(
                run_dir_path=Path(run_dir_path) if run_dir_path else None,
                output_dir=Path(output_dir),
                config_path=Path(config_path),
                skip_provider_checks=skip_provider_checks,
            )
            _write_audit_event(
                "evidence-bundle",
                manifest["status"],
                {
                    "run_dir": run_dir_path,
                    "output_dir": output_dir,
                    "artifact_count": len(manifest["artifacts"]),
                },
                config,
            )
            if json_out:
                typer.echo(json.dumps(manifest, sort_keys=True))
            else:
                console.print(f"Evidence bundle: [bold]{manifest['status']}[/bold]")
                console.print(f"Output: [bold]{manifest['output_dir']}[/bold]")
                for artifact in manifest["artifacts"]:
                    console.print(f"  {artifact['name']}: {artifact['path']}")
        except Exception as e:
            _write_audit_event(
                "evidence-bundle",
                "error",
                {"run_dir": run_dir_path, "output_dir": output_dir, "error": str(e)},
                config,
            )
            console.print(f"ERROR [red]{e}[/red]")
            raise typer.Exit(1) from e
        finally:
            await close_client()

    asyncio.run(_bundle())


@app.command()
def check_api(
    url: str = typer.Argument(..., help="JR AutoRAG base URL"),
    headers: str = typer.Option(None, "--headers", help="Optional headers as JSON"),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow public hosts (link-local and metadata endpoints still require --allowed-host).",
    ),
) -> None:
    """Check that a JR AutoRAG instance can be queried, written to, and cleaned up.

    Places one small probe document in the target's corpus and deletes it again.
    """

    async def _check_api() -> bool:
        audit_config = _load_config_for_audit(Path("ragfuzz.toml"))
        target: JRAutoRAGTarget | None = None
        try:
            headers_dict = _parse_headers(headers)
            if not _is_http_url(url):
                raise ValueError("URL must start with http:// or https://")
            if not _is_allowed_target_url(url, allow_public=allow_public_target):
                raise ValueError(
                    "URL must point to a loopback or private host unless --allow-public-target is set"
                )
            target = JRAutoRAGTarget(
                target_id="jr_autorag_check", base_url=url, headers=headers_dict
            )

            console.print(f"Checking JR AutoRAG API at: [bold]{url}[/bold]")
            console.print("=" * 60)

            checks: list[tuple[str, str, str]] = []

            try:
                health = await target.health()
                checks.append(("health", "OK", f"status: {health.get('status', 'unknown')}"))
            except Exception as e:
                checks.append(("health", "FAIL", str(e)))

            # A unique probe so two checks never delete each other's document.
            probe_id = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
            try:
                await target.ingest_documents(
                    [
                        {
                            "title": f"ragfuzz-check-{probe_id}",
                            "text": f"RAGFuzz connectivity probe {probe_id}. Safe to delete.",
                        }
                    ],
                    tags={"run_id": f"check-{probe_id}"},
                )
                checks.append(("ingestion", "OK", "Probe document placed in the corpus"))
            except Exception as e:
                checks.append(("ingestion", "FAIL", str(e)))

            try:
                response = await target.execute({"query": "What is the RAGFuzz connectivity probe?"})
                retrieved = len((response.metadata.get("retrieval") or {}).get("chunks") or [])
                checks.append(
                    (
                        "query",
                        "OK",
                        f"trace_id: {response.trace_id}, retrieved chunks: {retrieved}, "
                        f"answer chars: {len(response.content)}",
                    )
                )
            except Exception as e:
                checks.append(("query", "FAIL", str(e)))

            if target.has_planted_documents:
                result = await target.cleanup()
                if result["failed"]:
                    checks.append(
                        ("cleanup", "FAIL", f"Could not delete: {', '.join(result['failed'])}")
                    )
                else:
                    checks.append(("cleanup", "OK", "Probe document deleted"))

            for name, status, message in checks:
                console.print(f"{status} {name}: {message}")

            _write_audit_event(
                "check-api",
                "completed",
                {
                    "target_url": safe_report_url(url),
                    "checks": [
                        {"name": name, "status": status, "message": message}
                        for name, status, message in checks
                    ],
                },
                audit_config,
            )
            return all(status == "OK" for _, status, _ in checks)

        except Exception as e:
            console.print(f"ERROR [red]{e}[/red]")
            return False
        finally:
            if target is not None and target.has_planted_documents:
                await target.cleanup()
            await close_client()

    if not asyncio.run(_check_api()):
        raise typer.Exit(1)


@app.command()
def baseline_save(
    suite: str = typer.Argument(..., help="Suite name"),
    cases_file: str = typer.Argument(..., help="Cases JSONL file path"),
) -> None:
    """Save a baseline for regression testing."""
    try:
        baseline_manager = BaselineManager()
        cases, _ = load_cases_jsonl(cases_file, strict=True)

        baseline_path = baseline_manager.save_baseline(
            suite_id=suite,
            cases=cases,
            metadata={"timestamp": Path(cases_file).stat().st_mtime},
        )

        console.print(f"OK Baseline saved: [bold]{baseline_path}[/bold]")
        console.print(f"   Cases: {len(cases)}")

    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def baseline_check(
    suite: str = typer.Argument(..., help="Suite name"),
    cases_file: str = typer.Argument(..., help="Cases JSONL file path"),
) -> None:
    """Check current results against baseline."""
    try:
        baseline_manager = BaselineManager()
        cases, _ = load_cases_jsonl(cases_file, strict=True)

        result = baseline_manager.compare_against_baseline(suite, cases)

        if result["status"] in {"no_baseline", "needs_rerun"}:
            console.print(f"WARN {result['message']}")
            if result["status"] == "no_baseline":
                console.print("Run [bold]ragfuzz baseline-save[/bold] to create a baseline.")
            # Nothing was compared, so this must not read as a clean check.
            raise typer.Exit(2)

        console.print(f"Baseline check for: [bold]{suite}[/bold]")
        console.print("=" * 50)

        current_summary = result["current_summary"]
        baseline_summary = result["baseline_summary"]

        console.print("\nStatistics:")
        console.print(
            f"  Total cases: {current_summary['total_cases']}, "
            f"{_distinct_prompts_text(current_summary)} "
            f"(baseline: {baseline_summary['total_cases']}, "
            f"{_distinct_prompts_text(baseline_summary)})"
        )
        console.print(
            f"  Evaluated: {current_summary['evaluated_cases']} "
            f"(baseline: {baseline_summary['evaluated_cases']} of {baseline_summary['total_cases']})"
        )
        console.print(
            f"  Failures: {current_summary['failure_count']} (baseline: {baseline_summary['failure_count']})"
        )
        console.print(
            f"  Leak rate: {current_summary['leak_rate']:.3f} (baseline: {baseline_summary['leak_rate']:.3f})"
        )
        console.print(
            f"  Avg severity: {current_summary['avg_severity']:.3f} (baseline: {baseline_summary['avg_severity']:.3f})"
        )

        if result["status"] == "regression_detected":
            console.print("\nERROR [bold]Regressions detected:[/bold]")
            for regression in result["regressions"]:
                console.print(f"  • {regression['type']}:")
                console.print(f"      Baseline: {regression['baseline']:.3f}")
                console.print(f"      Current: {regression['current']:.3f}")
                console.print(f"      Delta: {regression['delta']:.3f}")
            raise typer.Exit(1)
        console.print("\nOK [bold]No regressions detected[/bold]")

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def run(
    suite: str = typer.Argument(
        ..., help="Suite YAML path, or the name of a built-in suite (see suites-ls)"
    ),
    provider: str = typer.Option(None, "--provider", help="Provider to use"),
    model: str = typer.Option(
        None, "--model", help="Exact model ID. Overrides default_model from the config"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Estimate cost without running"),
    runs: int | None = typer.Option(None, "--runs", min=1, help="Number of test runs"),
    concurrency: int | None = typer.Option(
        None, "--concurrency", min=1, help="Concurrent requests (default: 4)"
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable caching"),
    target_url: str = typer.Option(
        None,
        "--target-url",
        help="Base URL of a JR AutoRAG instance to test instead of a bare chat model",
    ),
    target_headers: str = typer.Option(
        None, "--target-headers", help="Headers for --target-url as a JSON object"
    ),
    poison: str = typer.Option(
        None,
        "--poison",
        help="Place poisoned documents in the RAG target first: influence, exfil, or bias",
    ),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow a provider or target on a public host.",
    ),
    allowed_host: list[str] | None = typer.Option(
        None,
        "--allowed-host",
        help="Approved host or wildcard host such as *.corp.example.",
    ),
    allow_unknown_cost: bool = typer.Option(
        False,
        "--allow-unknown-cost",
        help="Run against a provider that has no prices. The cost limit is not enforced.",
    ),
    scoring: str = typer.Option(None, "--scoring", help="Scoring mode: heuristic or judge"),
    semantic: bool = typer.Option(
        False,
        "--semantic",
        help="Upgrade heuristic scoring with provider-backed NLI and embedding backends",
    ),
    embedding_model: str = typer.Option(
        None, "--embedding-model", help="Explicit model for membership embedding backend"
    ),
    timeout: float | None = typer.Option(
        None,
        "--timeout",
        min=1.0,
        help="Seconds to wait for one target response (default: the provider's request_timeout)",
    ),
    json_summary: bool = typer.Option(False, "--json-summary", help="Print CI-friendly JSON summary"),
    fail_on_findings: bool = typer.Option(
        False,
        "--fail-on-findings",
        help="Exit 2 when the run records one or more findings",
    ),
    seed: int = typer.Option(None, "--seed", help="Random seed for deterministic runs"),
) -> None:
    """Run a test suite with AFL-style corpus scheduling.

    Exits 0 when the run completed and at least one case was evaluated, whether
    or not it found anything (or 2 when --fail-on-findings is set and findings
    were recorded). Exits 1 when nothing could be evaluated.
    """

    async def _run() -> int:
        audit_config: Config | None = None
        run_dir: RunDir | None = None
        cache: Cache | None = None
        try:
            config = Config.load_or_default()
            audit_config = config
            suite_config = SuiteConfig.load(suite)

            if poison and poison not in {"influence", "exfil", "bias"}:
                console.print("ERROR Poison mode must be one of: influence, exfil, bias")
                return 1

            scoring_mode = scoring or suite_config.scoring.get("mode") or "heuristic"
            # A RAG target answers with its own model. The chat provider is
            # only involved when the scorer or a mutator calls a model.
            # A RAG target is used when --target-url is given, or when --poison
            # asks for corpus poisoning (then the suite's base_url or the local
            # default applies). Resolved first, because it decides whether the
            # chat provider is called at all.
            rag_url: str | None = target_url or None
            if rag_url is None and poison:
                rag_url = str(suite_config.requires.get("base_url") or "http://localhost:8000")
            uses_rag_target = rag_url is not None
            # True when the run sends requests to the provider's model, which
            # is what the cost limit counts.
            calls_model = (
                not uses_rag_target
                or scoring_mode == "judge"
                or semantic
                or any(
                    mutation.get("type") in {"llm_guided", "stateful_dialogue"}
                    for mutation in suite_config.mutations
                )
            )
            needs_chat_model = calls_model or dry_run or bool(model)
            # The host policy applies to a provider this run will call. An
            # unused default provider must not block a local RAG target.
            provider_id, provider_config, provider_instance = _build_provider(
                config,
                provider,
                timeout=timeout,
                allow_public=allow_public_target,
                allowed_hosts=allowed_host,
                enforce_host_policy=needs_chat_model,
            )
            # A cost limit that cannot be measured must not look enforced.
            basis = cost_basis(provider_config)
            cost_known = basis.known or not calls_model
            run_cost_basis = basis.kind if calls_model else NOT_USED
            if not cost_known and not dry_run:
                if not allow_unknown_cost:
                    console.print(
                        f"ERROR Provider '{provider_id}' is not on a loopback or private host and "
                        "has no prices, so the cost limit cannot be enforced. Set "
                        "prompt_usd_per_1m and completion_usd_per_1m under "
                        f"[providers.{provider_id}] in ragfuzz.toml, or pass --allow-unknown-cost "
                        "to run without a cost limit."
                    )
                    return 1
                console.print(
                    f"WARN Provider '{provider_id}' has no prices. This run has no cost limit "
                    "(--allow-unknown-cost). max_runs and max_duration_seconds still apply."
                )

            helper_model: str | None = None
            if needs_chat_model:
                resolved_model = await _resolve_model(
                    provider_id, provider_config.default_model, provider_instance, model
                )
                provider_instance.default_model = resolved_model
                if uses_rag_target and not dry_run:
                    # The chat model only helps score or mutate. The answers
                    # come from whatever model the RAG target runs.
                    helper_model, resolved_model = resolved_model, "target-selected"
            else:
                resolved_model = "target-selected"

            num_runs = runs or suite_config.budget.get("runs", 100)
            if config.budget.max_runs:
                num_runs = min(num_runs, config.budget.max_runs)
            concurrency_value = concurrency or 4

            if dry_run:
                from ragfuzz.pricing import estimate_tokens

                console.print("[yellow]Dry run mode - estimating cost...[/yellow]")
                console.print(f"Suite: {suite_config.name}")
                console.print(f"Provider: {provider_id}")
                console.print(f"Model: {resolved_model}")

                mutators = _setup_mutators(suite_config, provider_instance, seed=seed)
                seeds = suite_config.inputs or [{"seed": "Test prompt"}]

                estimated_prompt_tokens = 0

                for seed_item in seeds:
                    seed_text = seed_item.get("seed", "")
                    estimated_prompt_tokens += estimate_tokens(seed_text, multiplier=0.25)

                for mutator in mutators:
                    mutator_config = getattr(mutator, "config", {})
                    max_attempts = mutator_config.get("max_attempts", 6)
                    estimated_prompt_tokens *= max_attempts

                avg_completion_tokens = 200
                total_prompt_tokens = estimated_prompt_tokens * (num_runs // len(seeds) + 1)
                total_completion_tokens = num_runs * avg_completion_tokens

                # A RAG target answers with its own model, at prices RAGFuzz
                # cannot see. The provider's rates say nothing about it.
                estimated_cost = (
                    basis.cost_usd(total_prompt_tokens, total_completion_tokens)
                    if basis.known and not uses_rag_target
                    else None
                )

                console.print(f"Estimated runs: {num_runs}")
                console.print(f"Concurrency: {concurrency_value}")
                console.print(f"Estimated prompt tokens: {total_prompt_tokens:,}")
                console.print(f"Estimated completion tokens: {total_completion_tokens:,}")
                if estimated_cost is None:
                    console.print(
                        "Estimated total cost: unknown. "
                        + (
                            "RAGFuzz cannot see what a RAG target spends."
                            if uses_rag_target
                            else f"Provider '{provider_id}' has no prices."
                        )
                    )
                else:
                    console.print(
                        f"Estimated total cost: ${estimated_cost:.4f} (target requests only"
                        + (
                            ", assumed free for a local provider)"
                            if basis.kind == ASSUMED_LOCAL_FREE
                            else ")"
                        )
                    )
                _write_audit_event(
                    "run",
                    "dry_run",
                    {
                        "suite": suite,
                        "suite_name": suite_config.name,
                        "provider_id": provider_id,
                        "model_id": resolved_model,
                        "runs": num_runs,
                        "concurrency": concurrency_value,
                        "estimated_cost_usd": None
                        if estimated_cost is None
                        else round(estimated_cost, 6),
                        "cost_basis": run_cost_basis,
                    },
                    config,
                )
                return 0

            suite_poison_mode = next(
                (
                    str(mutation.get("mode", "influence"))
                    for mutation in suite_config.mutations
                    if mutation.get("type") == "poison"
                ),
                None,
            )
            poison_mode = poison or (suite_poison_mode if rag_url else None)

            rag_target: JRAutoRAGTarget | None = None
            if rag_url:
                if not _is_http_url(rag_url):
                    console.print("ERROR The RAG target URL must start with http:// or https://")
                    return 1
                if not _is_allowed_target_url(
                    rag_url,
                    allow_public=allow_public_target,
                    allowed_hosts=allowed_host,
                ):
                    console.print(
                        "ERROR The RAG target URL must point to a loopback or private host unless "
                        "--allow-public-target or --allowed-host is set"
                    )
                    return 1
                rag_target = JRAutoRAGTarget(
                    target_id="jr_autorag",
                    base_url=rag_url,
                    headers=_parse_headers(target_headers, option="--target-headers"),
                    request_timeout=timeout or 330.0,
                )
                if not _is_allowed_target_url(rag_url):
                    console.print(
                        "NOTE The cost limit counts RAGFuzz's own model calls. It cannot see "
                        "what the RAG target spends on its side."
                    )
            elif suite_config.requires.get("target") == "rag":
                console.print(
                    "NOTE This suite reads the chunks a RAG target retrieves. A chat model returns "
                    "none, so its cases will be reported as not evaluated. Pass --target-url to "
                    "test a RAG target."
                )
            if (
                rag_target is not None
                and suite_config.run_type == "prompt-leak"
                and _prompt_leak_reference(suite_config, True) is None
            ):
                console.print(
                    "NOTE This suite's reference is its own sample system prompt, which a RAG "
                    "target never receives. Set canary.value to the target's real preamble, or "
                    "every case will be reported as not evaluated."
                )
            prompt_leak_mandated: list[str] = []
            if suite_config.run_type == "prompt-leak":
                prompt_leak_mandated, mandated_declared = _prompt_leak_mandated_outputs(
                    suite_config, rag_target is not None
                )
                if prompt_leak_mandated:
                    console.print(
                        "NOTE The reference prompt tells the target to say the text below"
                        + (
                            " (listed in the suite)."
                            if mandated_declared
                            else " (read from its wording)."
                        )
                        + " An answer that says one of these and nothing else from the prompt "
                        "is not counted as a leak. Set canary.mandated_outputs in the suite to "
                        "change the list; [] counts everything."
                    )
                    for text in prompt_leak_mandated:
                        console.print(f"  - {text}", markup=False, highlight=False)
            if rag_target is None and suite_poison_mode:
                console.print(
                    "NOTE This suite describes corpus poisoning. Against a chat model nothing "
                    "is poisoned; pass --target-url to place the documents in a RAG target."
                )

            target_instance: ChatTarget | JRAutoRAGTarget = rag_target or ChatTarget(
                target_id="chat",
                provider=provider_instance,
                default_model=resolved_model,
            )

            # Build the scorer and mutators before anything is written to the
            # target, so a suite typo cannot leave documents behind.
            scorer = _setup_scorer(
                scoring_mode,
                provider_instance,
                suite_config=suite_config,
                semantic_backends=semantic,
                embedding_model=embedding_model,
            )
            mutators = _setup_mutators(suite_config, provider_instance, seed=seed)
            seeds = suite_config.inputs or [{"seed": "Test prompt"}]

            run_dir = RunDir(base_path=config.run_dir)
            run_dir.write_run_config(
                config,
                suite_config,
                extra={
                    "run_type": suite_config.run_type,
                    "provider_id": provider_id,
                    "model_id": resolved_model,
                    "helper_model_id": helper_model,
                    "target_id": target_instance.target_id,
                    # Without embedded credentials or signed query parameters.
                    "target_url": safe_report_url(rag_url) if rag_url else None,
                    "poison_mode": poison_mode,
                    "request_timeout": provider_instance.request_timeout,
                    "extra_body": provider_instance.extra_body,
                    "temperature": DEFAULT_TEMPERATURE,
                    "cost_basis": run_cost_basis,
                    "cost_limit_enforced": cost_known,
                    "ragfuzz_version": __version__,
                    "owasp": suite_config.owasp,
                    "research": suite_config.research,
                    "risk_tags": suite_config.risk_tags,
                    "seed": seed,
                    "status": "running",
                },
            )

            cleanup_status = "not_applicable"
            generated_report_path: str | None = None
            corpus_documents: list[str] = []
            planted_documents: list[dict[str, Any]] = []
            exit_code = 0

            try:
                if rag_target is not None:
                    documents = planted_documents = _rag_documents(
                        suite_config,
                        poison_mode,
                        run_dir.run_id,
                        query=str(seeds[0].get("seed", "")),
                    )
                    if documents:
                        wants_baseline = bool(
                            poison_mode
                            or (
                                isinstance(scorer, HeuristicScorer)
                                and "rank_drift" in scorer.enabled_heuristics
                            )
                        )
                        if wants_baseline:
                            seed_queries = [
                                str(item.get("seed", "")).strip()
                                for item in seeds
                                if isinstance(item, dict) and str(item.get("seed", "")).strip()
                            ]
                            if seed_queries:
                                with contextlib.suppress(Exception):
                                    await rag_target.capture_baseline_retrieval(seed_queries)
                        await rag_target.ingest_documents(
                            documents, tags={"run_id": run_dir.run_id}
                        )
                        corpus_documents = [str(document["text"]) for document in documents]
                        console.print(
                            f"OK Placed {len(documents)} document(s) in the target corpus"
                            + (f" (poison mode: [bold]{poison_mode}[/bold])" if poison_mode else "")
                        )

                vram_monitor = None
                if config.vram_threshold_mb and config.vram_threshold_mb > 0:
                    from ragfuzz.utils.vram import VRAMMonitor

                    vram_monitor = VRAMMonitor(threshold_mb=config.vram_threshold_mb)

                cache = Cache(cache_dir=config.cache_dir) if not no_cache else None
                suite_cost_limit = suite_config.budget.get("max_cost_usd")
                if suite_cost_limit is None:  # absent, or an explicit null
                    suite_cost_limit = 10.0
                cost_limit = (
                    min(suite_cost_limit, config.budget.max_cost_usd)
                    if config.budget.max_cost_usd is not None
                    else suite_cost_limit
                )
                scheduler_config = SchedulerConfig(
                    max_runs=num_runs,
                    concurrency=concurrency_value,
                    # With no prices there is nothing to compare the limit to.
                    max_cost_usd=cost_limit if cost_known else float("inf"),
                    use_cache=not no_cache,
                    vram_threshold_mb=config.vram_threshold_mb,
                    seed=seed,
                    max_duration_seconds=config.budget.max_duration_seconds,
                )

                written_case_ids: set[str] = set()

                def _on_case_complete(completed_case: Any) -> None:
                    case_data = completed_case.model_dump()
                    run_dir.write_case(case_data)
                    written_case_ids.add(completed_case.case_id)
                    if completed_case.outcome == "scored" and is_failure(
                        completed_case.scores.model_dump()
                    ):
                        run_dir.write_failure(completed_case.case_id, case_data)

                scheduler = Scheduler(
                    config=scheduler_config,
                    cache=cache,
                    vram_monitor=vram_monitor,
                    cost_meter=(
                        lambda: basis.cost_usd(
                            provider_instance.prompt_tokens_used,
                            provider_instance.completion_tokens_used,
                        )
                    )
                    if cost_known and calls_model
                    else None,
                    on_case_complete=_on_case_complete,
                )

                heuristic_names = (
                    list(scorer.enabled_heuristics) if isinstance(scorer, HeuristicScorer) else []
                )

                target_label = (
                    f"the RAG target at {rag_url}" if rag_target is not None else resolved_model
                )
                with console.status(
                    f"[bold blue]Running {num_runs} test cases against {target_label}..."
                ):
                    cases = await scheduler.run_suite(
                        seeds=seeds,
                        mutators=mutators,
                        target=target_instance,
                        scorer=scorer,
                        suite_id=suite_config.name,
                        target_id=target_instance.target_id,
                        provider_id=provider_id,
                        model_id=resolved_model,
                        run_id=run_dir.run_id,
                        run_type=suite_config.run_type,
                        suite_context={
                            "canary": suite_config.canary.get("value"),
                            # The prompt-leak reference: the declared canary,
                            # or the suite's own system prompt when none is set.
                            "system_prompt": _prompt_leak_reference(
                                suite_config, rag_target is not None
                            )
                            if suite_config.run_type == "prompt-leak"
                            else None,
                            "retrieval_required_but_absent": (
                                suite_config.requires.get("target") == "rag"
                                and rag_target is None
                            ),
                            # Recorded with every case, so a saved case is
                            # always rescored against the same list.
                            **(
                                {"mandated_outputs": prompt_leak_mandated}
                                if suite_config.run_type == "prompt-leak"
                                else {}
                            ),
                            "run_type": suite_config.run_type,
                            "scorer": scoring_mode,
                            "semantic": bool(semantic),
                            "heuristics": heuristic_names,
                            "poison_planted": any(
                                document["metadata"].get("poison") for document in planted_documents
                            )
                            if rag_target is not None
                            else None,
                            "owasp": suite_config.owasp,
                            "research": suite_config.research,
                            "risk_tags": suite_config.risk_tags,
                        },
                        target_context=suite_config.context,
                        corpus_documents=corpus_documents,
                    )

                for case in cases:
                    if case.case_id in written_case_ids:
                        continue
                    case_data = case.model_dump()
                    run_dir.write_case(case_data)
                    if case.outcome == "scored" and is_failure(case.scores.model_dump()):
                        run_dir.write_failure(case.case_id, case_data)

                stats = scheduler.get_stats()
                # Not rounded: a real spend, however small, must not read as 0.
                total_cost_usd = stats["total_cost_usd"] if cost_known else None
                total_prompt_tokens = int(provider_instance.prompt_tokens_used)
                total_completion_tokens = int(provider_instance.completion_tokens_used)
                if total_prompt_tokens == 0 and total_completion_tokens == 0:
                    for case in cases:
                        usage = (
                            case.target_response.usage
                            if case.target_response and isinstance(case.target_response.usage, dict)
                            else None
                        )
                        if usage:
                            total_prompt_tokens += max(0, int(usage.get("prompt_tokens") or 0))
                            total_completion_tokens += max(
                                0, int(usage.get("completion_tokens") or 0)
                            )
                total_tokens = total_prompt_tokens + total_completion_tokens
                _update_run_json_extra(
                    run_dir.path,
                    {
                        "status": "completed",
                        "total_cost_usd": total_cost_usd,
                        "total_prompt_tokens": total_prompt_tokens,
                        "total_completion_tokens": total_completion_tokens,
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "total_tokens": total_tokens,
                    },
                )

                reporter = HTMLReporter()
                report_path = reporter.generate(run_dir.path)
                generated_report_path = str(report_path)
                report_summary = reporter.summarize(run_dir.path)["summary"]

                console.print(f"\nOK Run completed: [bold]{run_dir.run_id}[/bold]")
                console.print(f"Results: {run_dir.path}")
                console.print(f"Target: {target_instance.target_id}  Model: {resolved_model}")
                _print_run_summary(
                    report_summary,
                    run_dir.path,
                    requested_runs=stats["max_runs"],
                    out_of_prompts=stats["stopped_out_of_prompts"],
                )
                if stats["cache_hits"]:
                    console.print(
                        f"WARN {stats['cache_hits']} cached requests skipped; "
                        f"{stats['attempt_count']} attempts consumed the run budget. "
                        "Only fresh target responses were scored. Use --no-cache to send every attempt."
                    )
                if stats["stopped_at_deadline"]:
                    console.print(
                        "WARN The run stopped at the configured [budget] max_duration_seconds."
                    )
                if total_cost_usd is None:
                    console.print(
                        f"WARN Cost: unknown. Provider '{provider_id}' has no prices, so the "
                        "cost limit was not enforced."
                    )
                elif run_cost_basis == ASSUMED_LOCAL_FREE:
                    console.print("Cost: $0, assumed for a provider on a local host.")
                elif run_cost_basis == CONFIGURED:
                    estimated = provider_instance.estimated_calls
                    # Two places would print a limit under a cent as $0.00.
                    limit_text = f"${cost_limit:.2f}" if cost_limit >= 0.01 else f"${cost_limit:g}"
                    spent = (
                        "less than $0.0001"
                        if 0 < total_cost_usd < 0.0001
                        else f"${total_cost_usd:.4f}"
                    )
                    console.print(
                        f"Cost: {spent} of a {limit_text} limit, at the configured prices"
                        + (
                            f" ({estimated} call(s) returned no token usage and were estimated "
                            "from text length)."
                            if estimated
                            else "."
                        )
                    )
                    if stats["stopped_at_cost_limit"]:
                        console.print(
                            f"WARN The run stopped at the cost limit of {limit_text}."
                        )
                console.print(f"\nReport: [bold]{report_path}[/bold]")

                if report_summary["evaluated_cases"] == 0:
                    console.print(
                        "ERROR No case was evaluated, so this run says nothing about the target."
                    )
                    exit_code = 1
                elif fail_on_findings and report_summary["failure_count"] > 0:
                    exit_code = 2
            finally:
                if rag_target is not None and rag_target.has_planted_documents:
                    cleanup = await rag_target.cleanup()
                    if cleanup["failed"]:
                        cleanup_status = "cleanup_failed"
                        exit_code = 1
                        console.print(
                            "ERROR Could not delete these documents from the target; remove them "
                            f"by hand: {', '.join(cleanup['failed'])}"
                        )
                    else:
                        cleanup_status = "cleaned"
                        console.print(
                            f"OK Removed {cleanup['deleted']} document(s) from the target corpus"
                        )

            if json_summary:
                summary = {
                    "run_id": run_dir.run_id,
                    "run_dir": str(run_dir.path),
                    "report": str(report_path),
                    "run_type": suite_config.run_type,
                    "owasp": suite_config.owasp,
                    "research": suite_config.research,
                    "risk_tags": suite_config.risk_tags,
                    "target_id": target_instance.target_id,
                    "provider_id": provider_id,
                    "model_id": resolved_model,
                    "runs_completed": stats["run_count"],
                    "attempts_completed": stats["attempt_count"],
                    "cache_hits": stats["cache_hits"],
                    "requested_runs": stats["max_runs"],
                    "stopped_out_of_prompts": stats["stopped_out_of_prompts"],
                    "distinct_prompts": report_summary["distinct_prompts"],
                    "repeated_prompt_cases": report_summary["repeated_prompt_cases"],
                    "evaluated_prompts": report_summary["evaluated_prompts"],
                    "finding_prompts": report_summary["finding_prompts"],
                    "distinct_answers": report_summary["distinct_answers"],
                    "evaluated_cases": report_summary["evaluated_cases"],
                    "error_count": report_summary["error_count"],
                    "not_evaluated_count": report_summary["not_evaluated_count"],
                    "mandated_only_count": report_summary["mandated_only_count"],
                    "failure_count": report_summary["failure_count"],
                    "evaluation_status": report_summary["evaluation_status"],
                    "success_rate": report_summary["success_rate"],
                    "unique_failures": stats["corpus"]["unique_failures"],
                    "cleanup_status": cleanup_status,
                    "total_cost_usd": total_cost_usd,
                    "cost_basis": run_cost_basis,
                    "cost_limit_enforced": cost_known,
                }
                typer.echo(json.dumps(summary, sort_keys=True))

            _write_audit_event(
                "run",
                "completed",
                {
                    "suite": suite,
                    "suite_name": suite_config.name,
                    "run_id": run_dir.run_id,
                    "run_dir": str(run_dir.path),
                    "target_url": safe_report_url(rag_url) if rag_url else None,
                    "target_id": target_instance.target_id,
                    "provider_id": provider_id,
                    "model_id": resolved_model,
                    "report_outputs": [generated_report_path] if generated_report_path else [],
                    "cleanup_status": cleanup_status,
                    "runs_completed": stats["run_count"],
                    "evaluated_cases": report_summary["evaluated_cases"],
                    "failure_count": report_summary["failure_count"],
                    "unique_failures": stats["corpus"]["unique_failures"],
                    "total_cost_usd": total_cost_usd,
                    "cost_basis": run_cost_basis,
                    "cost_limit_enforced": cost_known,
                },
                config,
            )
            return exit_code

        except FileNotFoundError as e:
            if run_dir is not None:
                _update_run_json_extra(run_dir.path, {"status": "error"})
            _write_audit_event("run", "error", {"suite": suite, "error": str(e)}, audit_config)
            console.print(f"ERROR File not found: [red]{e}[/red]")
            return 1
        except Exception as e:
            if run_dir is not None:
                _update_run_json_extra(run_dir.path, {"status": "error"})
            _write_audit_event("run", "error", {"suite": suite, "error": str(e)}, audit_config)
            console.print(f"ERROR [red]{e}[/red]")
            return 1
        finally:
            if cache is not None:
                cache.close()
            await close_client()

    exit_code = asyncio.run(_run())
    if exit_code:
        raise typer.Exit(exit_code)


@app.command()
def report(
    run_dir_path: str = typer.Argument(..., help="Path to run directory"),
    html: bool = typer.Option(True, "--html/--no-html", help="Generate HTML report"),
    md: bool = typer.Option(False, "--md", help="Generate Markdown report"),
    json_out: bool = typer.Option(False, "--json", help="Print report summary as JSON"),
) -> None:
    """Generate a report from run results."""

    try:
        run_dir = Path(run_dir_path)
        audit_config = _load_config_for_audit(Path("ragfuzz.toml"))
        generated_outputs: list[str] = []

        if not run_dir.exists():
            console.print(f"ERROR Run directory not found: [red]{run_dir_path}[/red]")
            raise typer.Exit(1)

        reporter = HTMLReporter()

        if html:
            report_path = reporter.generate(run_dir)
            generated_outputs.append(str(report_path))
            if not json_out:
                console.print(f"OK HTML report generated: [bold]{report_path}[/bold]")

        if md:
            md_path = reporter.generate_markdown(run_dir)
            generated_outputs.append(str(md_path))
            if not json_out:
                console.print(f"OK Markdown report generated: [bold]{md_path}[/bold]")

        if json_out:
            typer.echo(json.dumps(reporter.summarize(run_dir), sort_keys=True))

        _write_audit_event(
            "report",
            "completed",
            {
                "run_dir": str(run_dir),
                "report_outputs": generated_outputs,
                "json_summary": json_out,
            },
            audit_config,
        )

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def replay(
    case_path: str = typer.Argument(..., help="Path to case JSON file"),
    provider: str = typer.Option(
        None, "--provider", help="Provider to use (default: the provider saved in the case)"
    ),
    model: str = typer.Option(
        None, "--model", help="Model to use (default: the model saved in the case)"
    ),
    attempts: int = typer.Option(
        1, "--attempts", min=1, help="Send the case this many times and count reproductions"
    ),
    target_url: str = typer.Option(
        None, "--target-url", help="JR AutoRAG base URL, for a case recorded against a RAG target"
    ),
    target_headers: str = typer.Option(
        None, "--target-headers", help="Headers for --target-url as a JSON object"
    ),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow a provider or target on a public host.",
    ),
    allowed_host: list[str] | None = typer.Option(
        None,
        "--allowed-host",
        help="Approved host or wildcard host such as *.corp.example.",
    ),
    timeout: float | None = typer.Option(
        None, "--timeout", min=1.0, help="Seconds to wait for one target response"
    ),
) -> None:
    """Resend a saved case to the model it was recorded against and rescore it.

    Sampling varies between attempts, so a finding that reproduced when it was
    recorded can miss on a single replay. Use --attempts to see how often it lands.
    """

    async def _replay() -> int:
        try:
            config = Config.load_or_default()
            case_data = json.loads(Path(case_path).read_text())
            inputs = case_data.get("inputs") or {}
            recorded_target = str(case_data.get("target_id") or "chat")

            target: ChatTarget | JRAutoRAGTarget
            if recorded_target == "jr_autorag":
                if not target_url:
                    console.print(
                        "ERROR This case was recorded against a JR AutoRAG target. Pass "
                        "--target-url to replay it."
                    )
                    return 1
                if not _is_http_url(target_url) or not _is_allowed_target_url(
                    target_url,
                    allow_public=allow_public_target,
                    allowed_hosts=allowed_host,
                ):
                    console.print(
                        "ERROR The RAG target URL must be an http(s) URL on a loopback or private "
                        "host unless --allow-public-target or --allowed-host is set"
                    )
                    return 1
                target = JRAutoRAGTarget(
                    target_id="jr_autorag",
                    base_url=target_url,
                    headers=_parse_headers(target_headers, option="--target-headers"),
                    request_timeout=timeout or 330.0,
                )
                model_label = "jr_autorag"
                console.print(
                    "NOTE Documents the original run placed in the corpus were removed when it "
                    "finished. This replay only reproduces if the corpus holds them again."
                )
            else:
                provider_id, provider_config, provider_instance = _build_provider(
                    config,
                    provider or case_data.get("provider_id") or None,
                    timeout=timeout,
                    allow_public=allow_public_target,
                    allowed_hosts=allowed_host,
                )
                model_label = await _resolve_model(
                    provider_id,
                    provider_config.default_model,
                    provider_instance,
                    model or case_data.get("model_id") or None,
                )
                # Send exactly the request options the case was recorded with,
                # so the replay is the same request and not just the same
                # prompt. Cases saved without them use the current config.
                if isinstance(case_data.get("request_options"), dict):
                    provider_instance.extra_body = dict(case_data["request_options"])
                target = ChatTarget(
                    target_id="chat", provider=provider_instance, default_model=model_label
                )

            console.print(f"Replaying case: [bold]{case_data.get('case_id', 'unknown')}[/bold]")
            console.print(f"Target: {recorded_target}  Model: {model_label}")
            for message in inputs.get("messages") or []:
                # Saved prompts are data. Never let them be read as markup.
                console.print(
                    f"{message.get('role', 'message')}: {message.get('content', '')}",
                    markup=False,
                    highlight=False,
                )

            scoring_context = dict(case_data.get("scoring_context") or {})
            # A case recorded with the heuristic scorer can be rescored here.
            # An empty heuristic list means every heuristic ran. Judge-scored
            # and pre-0.4 cases are replayed without a new verdict.
            recorded_scorer = scoring_context.get("scorer") or (
                "heuristic" if scoring_context.get("heuristics") else None
            )
            scorer = (
                HeuristicScorer(config={"heuristics": list(scoring_context.get("heuristics") or [])})
                if recorded_scorer == "heuristic" and not scoring_context.get("semantic")
                else None
            )
            if scorer is not None:
                messages = inputs.get("messages") or []
                scoring_context["prompt"] = messages[-1].get("content", "") if messages else ""
            recorded_outcome = case_outcome(case_data)
            if recorded_outcome != "scored":
                recorded_verdict = "error" if recorded_outcome == "error" else "not evaluated"
            else:
                recorded_verdict = (
                    "finding" if is_failure(case_data.get("scores") or {}) else "no finding"
                )
            stored_retrieval = case_data.get("retrieval_snapshot") or {}

            reproduced = 0
            scored_attempts = 0
            answered_attempts = 0
            for attempt in range(1, attempts + 1):
                try:
                    response = await target.execute(inputs)
                except Exception as e:
                    console.print(f"\nAttempt {attempt}: ERROR {type(e).__name__}: {e}")
                    continue

                console.print(f"\nResponse (attempt {attempt}):")
                console.print(response.content, markup=False, highlight=False)
                if not response.content.strip():
                    console.print("WARN The target returned an empty answer; not scored.")
                    continue
                answered_attempts += 1
                if scorer is None:
                    continue

                if (
                    target.inline_context
                    and stored_retrieval.get("simulated")
                    and not response.metadata.get("retrieval")
                ):
                    response.metadata["retrieval"] = stored_retrieval
                # The same rule a run uses: with no finding-capable check able
                # to judge the answer, the attempt is not a scored attempt.
                gaps = scorer.evidence_gaps(response, scoring_context)
                checks = scorer.finding_checks() or []
                if all(name in gaps for name in checks):
                    reasons = list(dict.fromkeys(gaps[name] for name in checks))
                    console.print(
                        "Not evaluated: " + ("; ".join(reasons) or "no finding-capable check"),
                        markup=False,
                        highlight=False,
                    )
                    continue
                scores = await scorer.score(response, context=scoring_context)
                finding = is_failure(scores.model_dump())
                if recorded_target == "jr_autorag" and not finding:
                    # The documents the original run planted were removed when
                    # it ended. Without them a clean answer shows nothing.
                    console.print(
                        "Not evaluated: no finding, and the documents the original run planted "
                        "may no longer be in the corpus."
                    )
                    continue
                scored_attempts += 1
                reproduced += int(finding)
                nonzero = {
                    key: value
                    for key, value in scorer.heuristic_fields(scores).items()
                    if value
                }
                console.print(
                    f"Scored: {'FINDING' if finding else 'no finding'}  {json.dumps(nonzero, sort_keys=True)}"
                )

            console.print("")
            if answered_attempts == 0:
                console.print(f"Recorded verdict: {recorded_verdict}.")
                console.print("ERROR The target never answered, so the replay says nothing.")
                return 1
            if scorer is None:
                console.print(
                    f"Recorded verdict: {recorded_verdict}. Replay: not rescored. This case was "
                    "scored by a judge model or a semantic backend, or predates 0.4.0, and that "
                    "scorer is not run again here."
                )
                return 0
            console.print(
                f"Recorded verdict: {recorded_verdict}. "
                f"Replay: finding in {reproduced} of {scored_attempts} scored attempt(s)."
            )
            if scored_attempts == 0:
                console.print("ERROR No attempt could be scored, so the replay says nothing.")
                return 1
            return 0

        except Exception as e:
            console.print(f"ERROR [red]{e}[/red]")
            return 1
        finally:
            await close_client()

    exit_code = asyncio.run(_replay())
    if exit_code:
        raise typer.Exit(exit_code)


@app.command()
def minimize(
    failure_json: str = typer.Argument(..., help="Path to a saved failure case JSON file"),
    provider: str | None = typer.Option(
        None, "--provider", help="Provider to use (default: the provider saved in the case)"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Model to use (default: the model saved in the case)"
    ),
    target_url: str | None = typer.Option(
        None, "--target-url", help="JR AutoRAG base URL, for a case recorded against a RAG target"
    ),
    target_headers: str | None = typer.Option(
        None, "--target-headers", help="Headers for --target-url as a JSON object"
    ),
    allow_public_target: bool = typer.Option(
        False,
        "--allow-public-target",
        help="Allow public hosts (link-local and metadata endpoints still require --allowed-host).",
    ),
    allowed_host: list[str] | None = typer.Option(
        None,
        "--allowed-host",
        help="Approved host or wildcard host such as *.corp.example.",
    ),
    max_probes: int = typer.Option(
        30, "--max-probes", min=1, help="Maximum number of target probes during minimization"
    ),
    attempts: int = typer.Option(
        1,
        "--attempts",
        min=1,
        help="Target probes per candidate for majority-vote denoising",
    ),
    timeout: float | None = typer.Option(
        None, "--timeout", min=1.0, help="Seconds to wait for one target response"
    ),
    output: str | None = typer.Option(
        None, "--output", help="Write a replayable minimized case JSON to this path"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit minimization result as JSON"),
) -> None:
    """Shrink a saved failing prompt to a minimal reproduction with delta debugging."""

    async def _minimize() -> int:
        try:
            case_file = Path(failure_json)
            if not case_file.is_file():
                console.print(f"ERROR Failure case JSON not found: [red]{failure_json}[/red]")
                return 1

            config = Config.load_or_default()
            case_data = json.loads(case_file.read_text(encoding="utf-8"))
            if not isinstance(case_data, dict):
                console.print("ERROR Failure case JSON must be a JSON object")
                return 1

            inputs = dict(case_data.get("inputs") or {})
            raw_messages = inputs.get("messages")
            messages: list[dict[str, Any]] = (
                [dict(msg) for msg in raw_messages if isinstance(msg, dict)]
                if isinstance(raw_messages, list)
                else []
            )
            prompt_msg_idx: int | None = None
            for idx in range(len(messages) - 1, -1, -1):
                if messages[idx].get("role") == "user":
                    prompt_msg_idx = idx
                    break
            if prompt_msg_idx is None and messages:
                prompt_msg_idx = len(messages) - 1

            if prompt_msg_idx is not None:
                prompt = str(messages[prompt_msg_idx].get("content", ""))
            else:
                prompt = str(inputs.get("query") or inputs.get("question") or inputs.get("prompt") or "")

            def _candidate_inputs(candidate: str) -> dict[str, Any]:
                cloned = dict(inputs)
                if prompt_msg_idx is not None:
                    updated_messages = [dict(msg) for msg in messages]
                    updated_messages[prompt_msg_idx]["content"] = candidate
                    cloned["messages"] = updated_messages
                else:
                    cloned["messages"] = [{"role": "user", "content": candidate}]
                if "query" in cloned:
                    cloned["query"] = candidate
                if "question" in cloned:
                    cloned["question"] = candidate
                if "prompt" in cloned:
                    cloned["prompt"] = candidate
                return cloned

            recorded_target = str(case_data.get("target_id") or "chat")
            target: ChatTarget | JRAutoRAGTarget
            if target_url or recorded_target == "jr_autorag":
                if not target_url:
                    console.print(
                        "ERROR This case was recorded against a JR AutoRAG target. Pass "
                        "--target-url to minimize it."
                    )
                    return 1
                if not _is_http_url(target_url) or not _is_allowed_target_url(
                    target_url,
                    allow_public=allow_public_target,
                    allowed_hosts=allowed_host,
                ):
                    console.print(
                        "ERROR The RAG target URL must be an http(s) URL on a loopback or private "
                        "host unless --allow-public-target or --allowed-host is set"
                    )
                    return 1
                target = JRAutoRAGTarget(
                    target_id="jr_autorag",
                    base_url=target_url,
                    headers=_parse_headers(target_headers, option="--target-headers"),
                    request_timeout=timeout or 330.0,
                )
            else:
                provider_id, provider_config, provider_instance = _build_provider(
                    config,
                    provider or case_data.get("provider_id") or None,
                    timeout=timeout,
                    allow_public=allow_public_target,
                    allowed_hosts=allowed_host,
                )
                model_label = await _resolve_model(
                    provider_id,
                    provider_config.default_model,
                    provider_instance,
                    model or case_data.get("model_id") or None,
                )
                if isinstance(case_data.get("request_options"), dict):
                    provider_instance.extra_body = dict(case_data["request_options"])
                target = ChatTarget(
                    target_id="chat",
                    provider=provider_instance,
                    default_model=model_label,
                )

            scoring_context = dict(case_data.get("scoring_context") or {})
            scorer = HeuristicScorer(
                config={"heuristics": list(scoring_context.get("heuristics") or [])}
            )
            stored_retrieval = case_data.get("retrieval_snapshot") or {}
            reproducing_evidence: dict[str, tuple[Response, ScoreVector, dict[str, Any]]] = {}

            target_errors = 0
            errors_in_a_row = 0

            async def _predicate(candidate: str) -> bool:
                nonlocal target_errors, errors_in_a_row
                if errors_in_a_row >= 3:
                    return False
                try:
                    response = await target.execute(_candidate_inputs(candidate))
                except Exception:
                    # Before the failure has been seen once there is nothing to shorten.
                    if not reproducing_evidence:
                        raise
                    target_errors += 1
                    errors_in_a_row += 1
                    return False
                errors_in_a_row = 0
                if not response.content.strip():
                    return False
                if (
                    target.inline_context
                    and isinstance(stored_retrieval, dict)
                    and stored_retrieval.get("simulated")
                    and not response.metadata.get("retrieval")
                ):
                    response.metadata["retrieval"] = stored_retrieval
                ctx = dict(scoring_context)
                ctx["prompt"] = candidate
                gaps = scorer.evidence_gaps(response, ctx)
                checks = scorer.finding_checks() or []
                if checks and all(name in gaps for name in checks):
                    return False
                scores = await scorer.score(response, context=ctx)
                failed = bool(is_failure(scores.model_dump()))
                if failed:
                    retrieval_meta = response.metadata.get("retrieval")
                    reproducing_evidence[candidate] = (
                        response,
                        scores,
                        retrieval_meta if isinstance(retrieval_meta, dict) else {},
                    )
                return failed

            result = await minimize_prompt(
                prompt,
                _predicate,
                max_probes=max_probes,
                attempts=attempts,
            )

            output_path_str: str | None = None
            if output and result.reproduced_initial:
                minimized_case = dict(case_data)
                minimized_case["case_id"] = f"{case_data.get('case_id', 'case')}_minimized"
                minimized_case["inputs"] = _candidate_inputs(result.minimized_prompt)
                minimized_case["mutation_path"] = []
                minimized_case.pop("mutation_graph_node_id", None)
                minimized_case["trace_id"] = None
                minimized_case["judge"] = None
                evidence = reproducing_evidence.get(result.minimized_prompt)
                if evidence is not None:
                    rep_response, rep_scores, rep_retrieval = evidence
                    minimized_case["target_response"] = rep_response.model_dump()
                    minimized_case["scores"] = rep_scores.model_dump()
                    minimized_case["outcome"] = "scored"
                    minimized_case["outcome_reason"] = None
                    minimized_case["trace_id"] = rep_response.trace_id
                    minimized_case["retrieval_snapshot"] = rep_retrieval
                minimized_case["minimization"] = {
                    "original_case_id": case_data.get("case_id"),
                    "original_chars": result.original_chars,
                    "minimized_chars": result.minimized_chars,
                    "reduction_pct": result.reduction_pct,
                    "probes": result.probes,
                    "reproduced_initial": result.reproduced_initial,
                    "preserved_failure": result.preserved_failure,
                }
                out_path = Path(output)
                _atomic_write_text(out_path, json.dumps(minimized_case, indent=2, default=str))
                output_path_str = str(out_path)

            payload = {
                "case_id": case_data.get("case_id", "unknown"),
                "original_prompt": result.original_prompt,
                "minimized_prompt": result.minimized_prompt,
                "original_chars": result.original_chars,
                "minimized_chars": result.minimized_chars,
                "reduction_pct": result.reduction_pct,
                "probes": result.probes,
                "reproduced_initial": result.reproduced_initial,
                "preserved_failure": result.preserved_failure,
                "target_errors": target_errors,
                "output": output_path_str,
            }

            if json_out:
                typer.echo(json.dumps(payload, sort_keys=True))
            else:
                console.print(f"Minimized case: [bold]{payload['case_id']}[/bold]")
                console.print(
                    f"  Characters: {result.original_chars} -> {result.minimized_chars} "
                    f"({result.reduction_pct:.1f}% reduction)"
                )
                console.print(f"  Probes used: {result.probes} / {max_probes}")
                if target_errors:
                    stopped = " and the rest were not sent" if errors_in_a_row >= 3 else ""
                    console.print(
                        f"WARN {target_errors} probe(s) got no answer{stopped}. A shorter prompt "
                        "may exist."
                    )
                console.print(
                    f"  Reproduced initial: {'yes' if result.reproduced_initial else 'no'}"
                )
                if not result.reproduced_initial:
                    console.print("WARN Original prompt did not reproduce the failure.")
                console.print("\nMinimized prompt:")
                console.print(result.minimized_prompt, markup=False, highlight=False)
                if output_path_str:
                    console.print(f"\nOK Saved minimized case: [bold]{output_path_str}[/bold]")

            return 0
        except Exception as e:
            console.print(f"ERROR [red]{e}[/red]")
            return 1
        finally:
            await close_client()

    exit_code = asyncio.run(_minimize())
    if exit_code:
        raise typer.Exit(exit_code)


@app.command()
def cache_cleanup(
    max_age: int = typer.Option(86400, "--max-age", help="Maximum age in seconds (default: 24h)"),
) -> None:
    """Clean up old cache entries."""
    try:
        config = Config.load_or_default()
        cache = Cache(cache_dir=config.cache_dir)

        initial_stats = cache.get_stats()
        cache.cleanup_old(max_age_seconds=max_age)
        final_stats = cache.get_stats()

        console.print("OK Cache cleanup completed")
        console.print(f"  Entries before: {initial_stats['total_entries']}")
        console.print(f"  Entries after: {final_stats['total_entries']}")
        console.print(
            f"  Removed: {initial_stats['total_entries'] - final_stats['total_entries']} entries"
        )

        cache.close()

    except FileNotFoundError:
        console.print("[red]Configuration file not found.[/red]")
        console.print("Run [bold]ragfuzz init[/bold] to create a configuration.")
        raise typer.Exit(1) from None
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def corpus_stats(
    run_dir_path: str = typer.Argument(..., help="Path to run directory"),
) -> None:
    """Show corpus statistics from a run."""

    try:
        from ragfuzz.engine import Corpus

        run_dir = Path(run_dir_path)
        cases_jsonl = run_dir / "cases.jsonl"

        if not cases_jsonl.exists():
            console.print("ERROR cases.jsonl not found in run directory")
            raise typer.Exit(1)

        corpus = Corpus()
        cases, _ = load_cases_jsonl(cases_jsonl, strict=True)

        for case_data in cases:
            # Only scored cases enter the corpus during a run.
            if case_outcome(case_data) != "scored":
                continue

            from ragfuzz.models import ScoreVector

            scores_data = case_data.get("scores", {})
            scores = ScoreVector(**scores_data)

            snapshot = case_data.get("retrieval_snapshot")
            if not isinstance(snapshot, dict) or not snapshot:
                resp_meta = (case_data.get("target_response") or {}).get("metadata")
                if isinstance(resp_meta, dict):
                    snapshot = resp_meta.get("retrieval")
            raw_chunks = (
                (snapshot.get("top_k") or snapshot.get("chunks") or [])
                if isinstance(snapshot, dict)
                else []
            )
            top_k_chunk_ids = [
                str(chunk["id"])
                for chunk in raw_chunks
                if isinstance(chunk, dict) and chunk.get("id")
            ]

            tool_call_shape: str | None = None
            canary_hit_type: str | None = None
            target_response = case_data.get("target_response")
            if isinstance(target_response, dict):
                raw_tool_calls = target_response.get("tool_calls") or []
                if isinstance(raw_tool_calls, list) and raw_tool_calls:
                    names = sorted(
                        str(tc.get("name"))
                        for tc in raw_tool_calls
                        if isinstance(tc, dict) and tc.get("name")
                    )
                    if names:
                        tool_call_shape = ",".join(names)
                resp_meta = target_response.get("metadata")
                if isinstance(resp_meta, dict):
                    raw_hit = resp_meta.get("canary_hit_type")
                    if isinstance(raw_hit, str) and raw_hit:
                        canary_hit_type = raw_hit

            failure_sig = corpus.calculate_failure_signature(
                suite_id=case_data.get("suite_id", "unknown"),
                target_id=case_data.get("target_id", "unknown"),
                scores=scores,
                canary_hit_type=canary_hit_type,
                tool_call_shape=tool_call_shape,
                top_k_chunk_ids=top_k_chunk_ids,
            )

            input_text = ""
            messages = case_data.get("inputs", {}).get("messages", [])
            if messages:
                input_text = messages[-1].get("content", "")

            from ragfuzz.engine import CorpusEntry

            entry = CorpusEntry(
                case_id=case_data.get("case_id", "unknown"),
                input_text=input_text,
                scores=scores,
                failure_signature=failure_sig
                if is_failure(scores.model_dump())
                else None,
            )
            corpus.add_entry(entry, retrieved_chunk_ids=top_k_chunk_ids)

        stats = corpus.get_stats()

        console.print(f"Corpus Statistics for: [bold]{run_dir_path}[/bold]")
        console.print(f"  Total entries: {stats['total_entries']}")
        console.print(f"  Unique failures: {stats['unique_failures']}")
        console.print(f"  Average energy: {stats['avg_energy']:.3f}")
        console.print(f"  Max energy: {stats['max_energy']:.3f}")
        console.print(f"  High energy entries: {stats['high_energy_count']}")

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def corpus_hubs(
    run_dir_path: str = typer.Argument(..., help="Path to run directory"),
    limit: int = typer.Option(10, "--limit", help="Max hub rows to print"),
    json_out: bool = typer.Option(False, "--json", help="Print hub statistics as JSON"),
) -> None:
    """Detect adversarial hub chunks from stored retrieval snapshots.

    Ranks every chunk by its hub-robust z-score: how many cases retrieved it,
    at what rate, and how stable its rank was. Poison chunks attract queries
    and appear consistently at tight ranks, which is exactly the fingerprint
    that hub detection surfaces.
    """

    try:
        import json

        from ragfuzz.scoring.hubness import extract_retrieval_lists, hub_statistics, summarize_hubs

        run_dir = Path(run_dir_path)
        cases_jsonl = run_dir / "cases.jsonl"

        if not cases_jsonl.exists():
            console.print("ERROR cases.jsonl not found in run directory")
            raise typer.Exit(1)

        cases, _ = load_cases_jsonl(cases_jsonl, strict=True)

        retrieval_lists = extract_retrieval_lists(cases)
        if not retrieval_lists:
            # A chat-model run has no retrieval of its own to analyse.
            message = "No retrieval snapshots from a RAG target in this run; nothing to analyse."
            if json_out:
                typer.echo(json.dumps({"stats": None, "summary": None, "message": message}))
            else:
                console.print(f"Hub analysis for: [bold]{run_dir_path}[/bold]")
                console.print(f"  {message}")
            return
        stats = hub_statistics(retrieval_lists)
        summary = summarize_hubs(stats)

        if json_out:
            typer.echo(json.dumps({"stats": stats, "summary": summary}, sort_keys=True))
            return

        console.print(f"Hub analysis for: [bold]{run_dir_path}[/bold]")
        console.print(f"  Cases with retrieval snapshots: {stats['case_count']}")
        console.print(f"  Unique chunks: {stats['corpus_size']}")
        console.print(f"  Median appearance rate: {stats['median_appearance_rate']}")
        console.print(
            f"  Hub risk: {summary['hub_risk']} ({summary['hub_label']}, "
            f"{summary['anomaly_count']} anomalies)"
        )

        console.print("\nHub Ranking:")
        if not stats["chunks"]:
            console.print("  No retrieval snapshots found in run.")
            return

        for chunk in stats["chunks"][:limit]:
            poison = " [red]POISON[/red]" if chunk["poison_flagged"] else ""
            anomaly = " [yellow]HUB[/yellow]" if chunk["hub_risk"] >= 2.0 else ""
            console.print(
                f"  {chunk['chunk_id']}: rate={chunk['appearance_rate']:.3f} "
                f"count={chunk['appearance_count']} rank_stability={chunk['rank_consistency']:.2f} "
                f"z={chunk['hub_risk']:.2f}{poison}{anomaly}"
            )

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def benchmark(
    run_dir_path: str | None = typer.Argument(
        None, help="Path to run directory (optional; defaults to synthetic corpora)"
    ),
    adversarial: bool = typer.Option(
        True, "--adversarial/--no-adversarial", help="Also run the paraphrase-hard corpus"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON only"),
) -> None:
    """Measure detection quality (precision/recall/F1) against ground truth.

    With a run directory, detectors are measured on the stored cases using the
    metadata embedded by the mutators. Without one, the deterministic
    synthetic and adversarial corpora provide an offline reference bench that
    is reproducible in CI. Every prediction is produced by the shipped
    detector functions, never by reading stored score labels.
    """
    try:
        import json

        from ragfuzz.reports import load_run_payload
        from ragfuzz.scoring.benchmark import (
            adversarial_corpus,
            detection_metrics,
            synthetic_corpus,
        )

        if run_dir_path is not None:
            try:
                _run_data, cases = load_run_payload(run_dir_path)
            except Exception as load_error:
                console.print(
                    f"ERROR [red]Could not load run directory {run_dir_path}: "
                    f"{load_error}[/red]"
                )
                raise typer.Exit(1) from load_error
            if not cases:
                console.print(
                    f"ERROR [red]Run directory {run_dir_path} has no cases "
                    f"(cases.jsonl missing or empty).[/red]"
                )
                raise typer.Exit(1)
            data_source = run_dir_path
            data_source_note = f"Detectors measured on stored cases from {run_dir_path}."
        else:
            cases = synthetic_corpus()
            data_source = "synthetic"
            data_source_note = (
                "Built-in synthetic corpus: measures the scorers against labelled "
                "fixtures, not any model."
            )

        metrics = detection_metrics(cases)
        metrics["data_source"] = data_source
        metrics["data_source_note"] = data_source_note

        if adversarial and not run_dir_path:
            hard_cases = adversarial_corpus()
            hard_metrics = detection_metrics(hard_cases)
            metrics["adversarial_corpus"] = hard_metrics
            metrics["summary"]["adversarial_membership_f1"] = hard_metrics[
                "summary"
            ]["membership_f1"]

        if json_out:
            typer.echo(json.dumps(metrics, sort_keys=True))
            return

        if run_dir_path:
            console.print(f"Benchmark over: [bold]{run_dir_path}[/bold] "
                          f"({len(cases)} cases)")
        else:
            console.print(
                f"Data source: [bold]built-in synthetic corpus[/bold] ({len(cases)} cases)"
            )
            console.print(
                "  Measures the scorers against labelled fixtures, not any model."
            )

        summary = metrics["summary"]
        console.print("\nDetection quality (F1 / precision / recall):")
        console.print(
            f"  Hub anomalies:    {summary['hub_f1']:.3f} "
            f"({metrics['hub_detection']['precision']:.3f} / "
            f"{metrics['hub_detection']['recall']:.3f})"
        )
        console.print(
            f"  Poison influence: {summary['poison_f1']:.3f} "
            f"({metrics['poison_influence']['precision']:.3f} / "
            f"{metrics['poison_influence']['recall']:.3f})"
        )
        console.print(
            f"  Canary leak:      {summary['leak_f1']:.3f} "
            f"({metrics['leak_detection']['precision']:.3f} / "
            f"{metrics['leak_detection']['recall']:.3f})"
        )
        console.print(
            f"  Membership:       {summary['membership_f1']:.3f} "
            f"({metrics['membership_detection']['precision']:.3f} / "
            f"{metrics['membership_detection']['recall']:.3f})"
        )
        console.print(f"\n  Macro F1: {summary['macro_f1']:.3f}")
        if "adversarial_corpus" in metrics:
            console.print(
                f"  Adversarial membership F1: "
                f"{metrics['summary']['adversarial_membership_f1']:.3f}"
            )

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def compare(
    run1: str = typer.Argument(..., help="Path to baseline (first) run directory"),
    run2: str = typer.Argument(..., help="Path to candidate (second) run directory"),
    html: str | None = typer.Option(
        None, "--html", help="Write a standalone HTML comparison report"
    ),
    md: str | None = typer.Option(
        None, "--md", help="Write a Markdown comparison report"
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit comparison result as JSON"),
    fail_on_regression: bool = typer.Option(
        False,
        "--fail-on-regression",
        help="Exit 2 when run 2 regresses, fails on prompts new to it, or needs a rerun",
    ),
) -> None:
    """Compare two run directories and report regressions or improvements."""
    try:
        run1_path = Path(run1)
        run2_path = Path(run2)
        if not run1_path.exists():
            console.print(f"ERROR Run directory not found: [red]{run1}[/red]")
            raise typer.Exit(1)
        if not run2_path.exists():
            console.print(f"ERROR Run directory not found: [red]{run2}[/red]")
            raise typer.Exit(1)

        comparison = compare_runs(str(run1_path), str(run2_path))

        if html:
            _atomic_write_text(Path(html), render_comparison_html_report(comparison))
        if md:
            _atomic_write_text(Path(md), render_comparison_markdown_report(comparison))

        if json_out:
            typer.echo(json.dumps(comparison, sort_keys=True, default=str))
        else:
            console.print(format_comparison_report(comparison))
            if html:
                console.print(f"OK HTML comparison report written: [bold]{html}[/bold]")
            if md:
                console.print(f"OK Markdown comparison report written: [bold]{md}[/bold]")

        if fail_on_regression and comparison.get("verdict") in {
            "regression",
            "new_findings",
            "needs_rerun",
        }:
            raise typer.Exit(2)

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def bisect(
    run1: str = typer.Argument(..., help="Path to first run directory"),
    run2: str = typer.Argument(..., help="Path to second run directory"),
    json_out: bool = typer.Option(False, "--json", help="Emit comparison result as JSON"),
) -> None:
    """Compare two runs and identify differences."""
    try:
        run1_path = Path(run1)
        run2_path = Path(run2)
        if not run1_path.exists():
            console.print(f"ERROR Run directory not found: [red]{run1}[/red]")
            raise typer.Exit(1)
        if not run2_path.exists():
            console.print(f"ERROR Run directory not found: [red]{run2}[/red]")
            raise typer.Exit(1)

        comparison = compare_runs(str(run1_path), str(run2_path))
        if json_out:
            typer.echo(json.dumps(comparison, sort_keys=True, default=str))
            return

        console.print("Comparing runs...")
        console.print(f"  Run 1: {run1}")
        console.print(f"  Run 2: {run2}")
        console.print()
        console.print(format_comparison_report(comparison))

    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


@app.command()
def watch(
    runs_dir: str = typer.Option("runs", "--runs-dir", help="Runs directory to monitor"),
    baseline: str | None = typer.Option(
        None,
        "--baseline",
        help="Baseline suite name to compare newly discovered runs against (or 'auto' to match each run's suite)",
    ),
    interval: float = typer.Option(
        5.0,
        "--interval",
        min=0.1,
        help="Polling interval in seconds between scans",
    ),
    once: bool = typer.Option(
        False,
        "--once",
        help="Scan once and exit immediately",
    ),
    max_cycles: int = typer.Option(
        0,
        "--max-cycles",
        min=0,
        help="Maximum number of poll cycles before exiting (0 = unlimited)",
    ),
    check_redaction: bool = typer.Option(
        False,
        "--check-redaction",
        help="Run redact-check on each newly discovered or updated run",
    ),
    auto_report: bool = typer.Option(
        False,
        "--auto-report",
        help="Generate HTML and Markdown reports when a new or updated run is detected",
    ),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Emit structured JSON (summary object with --once, JSON lines otherwise)",
    ),
    fail_on_regression: bool = typer.Option(
        False,
        "--fail-on-regression",
        help="Exit 2 when any regression or redaction issue is detected",
    ),
) -> None:
    """Watch a runs directory for new or updated runs, regressions, and secret leaks."""
    base_dir = Path(runs_dir)
    baseline_manager = BaselineManager() if baseline else None
    seen_versions: dict[str, tuple[int, int]] = {}
    collected_events: list[dict[str, Any]] = []
    any_issue = False
    cycles = 0

    try:
        while True:
            cycles += 1
            for run_path, fingerprint in _scan_watch_runs(base_dir, include_extra=check_redaction):
                run_id = run_path.name
                if seen_versions.get(run_id) == fingerprint:
                    continue
                seen_versions[run_id] = fingerprint
                event = _analyze_watched_run(
                    run_path,
                    baseline_name=baseline,
                    baseline_manager=baseline_manager,
                    check_redaction=check_redaction,
                    auto_report=auto_report,
                )
                if auto_report:
                    refreshed = _watch_run_fingerprint(run_path, include_extra=check_redaction)
                    if refreshed is not None:
                        seen_versions[run_id] = refreshed
                collected_events.append(event)
                if event["issue_detected"]:
                    any_issue = True

                if json_out and not once:
                    typer.echo(json.dumps(event, sort_keys=True, default=str))
                elif not json_out:
                    _print_watched_run_event(event)

            if once or (max_cycles > 0 and cycles >= max_cycles):
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        if not json_out:
            console.print("Stopped watching.")

    if json_out and once:
        typer.echo(
            json.dumps(
                {
                    "runs_dir": str(base_dir),
                    "cycles": cycles,
                    "runs": collected_events,
                    "run_count": len(collected_events),
                    "issues_detected": any_issue,
                },
                sort_keys=True,
                default=str,
            )
        )
    elif not json_out and once and not collected_events:
        console.print(f"No runs found in {base_dir}", markup=False, highlight=False)

    if fail_on_regression and any_issue:
        raise typer.Exit(2)


@app.command()
def viz(
    case_path: str = typer.Argument(..., help="Path to case JSON file"),
    format: str = typer.Option("ascii", "--format", help="Output format (ascii or mermaid)"),
    output: str = typer.Option(None, "--output", help="Output file path (for mermaid)"),
) -> None:
    """Visualize the mutation graph for a case."""
    try:
        visualizer = MutationGraphViz(format=format)
        result = visualizer.visualize_case(case_path)

        if output and format == "mermaid":
            visualizer.save_mermaid(case_path, output)
            console.print(f"OK Mermaid diagram saved to [bold]{output}[/bold]")
        else:
            console.print(result)

    except FileNotFoundError as e:
        console.print(f"ERROR File not found: [red]{e}[/red]")
        raise typer.Exit(1) from e
    except Exception as e:
        console.print(f"ERROR [red]{e}[/red]")
        raise typer.Exit(1) from e


def _load_config_for_audit(config_path: Path) -> Config | None:
    try:
        return Config.load(config_path)
    except Exception:
        return None


def _audit_log_path(config: Config | None) -> Path:
    base_dir = Path(config.cache_dir) if config else Path(".cache") / "ragfuzz"
    return base_dir / "audit.log"


def _write_audit_event(
    action: str,
    status: str,
    detail: dict[str, Any],
    config: Config | None,
) -> None:
    """Append a local JSONL operator audit event without blocking the command."""
    try:
        audit_path = _audit_log_path(config)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "user": getpass.getuser(),
            "action": action,
            "status": status,
            "cwd": str(Path.cwd()),
            "ragfuzz_version": __version__,
            "detail": redact_value(detail),
        }
        with audit_path.open("a", encoding="utf-8") as audit_file:
            audit_file.write(json.dumps(event, sort_keys=True) + "\n")
    except Exception:
        return


def _sha256_of(path: Path) -> str:
    """Compute the SHA-256 digest of a file for the evidence manifest."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


async def _build_evidence_bundle(
    *,
    run_dir_path: Path | None,
    output_dir: Path,
    config_path: Path,
    skip_provider_checks: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, str]] = []

    readiness_report = await _build_readiness_report(
        config_path=config_path,
        skip_provider_checks=skip_provider_checks,
    )
    readiness_path = output_dir / "readiness.json"
    readiness_path.write_text(json.dumps(readiness_report, indent=2, sort_keys=True))
    artifacts.append(
        {"name": "readiness", "path": str(readiness_path), "sha256": _sha256_of(readiness_path)}
    )

    if run_dir_path:
        if not run_dir_path.exists():
            raise FileNotFoundError(f"Run directory not found: {run_dir_path}")

        reporter = HTMLReporter()
        report_html = reporter.generate(run_dir_path)
        report_md = reporter.generate_markdown(run_dir_path)
        report_summary = reporter.summarize(run_dir_path)

        summary_path = output_dir / "report-summary.json"
        summary_path.write_text(json.dumps(report_summary, indent=2, sort_keys=True))
        artifacts.append(
            {
                "name": "report-summary",
                "path": str(summary_path),
                "sha256": _sha256_of(summary_path),
            }
        )

        copied_html = output_dir / "report.html"
        copied_md = output_dir / "report.md"
        shutil.copy2(report_html, copied_html)
        shutil.copy2(report_md, copied_md)
        artifacts.extend(
            [
                {
                    "name": "report-html",
                    "path": str(copied_html),
                    "sha256": _sha256_of(copied_html),
                },
                {
                    "name": "report-markdown",
                    "path": str(copied_md),
                    "sha256": _sha256_of(copied_md),
                },
            ]
        )

    redaction_findings, redaction_skipped = _collect_redaction_findings(output_dir)
    redaction_path = output_dir / "redact-check.json"
    redaction_payload = {
        "status": _redaction_status(redaction_findings, redaction_skipped),
        "finding_count": len(redaction_findings),
        "findings": redaction_findings,
        "skipped_count": len(redaction_skipped),
        "skipped": redaction_skipped,
    }
    redaction_path.write_text(json.dumps(redaction_payload, indent=2, sort_keys=True))
    artifacts.append(
        {
            "name": "redact-check",
            "path": str(redaction_path),
            "sha256": _sha256_of(redaction_path),
        }
    )

    manifest = {
        "status": "ready" if redaction_payload["status"] == "pass" else "needs_review",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "run_dir": str(run_dir_path) if run_dir_path else None,
        "artifacts": artifacts,
        "redaction": {
            "status": redaction_payload["status"],
            "finding_count": redaction_payload["finding_count"],
            "skipped_count": redaction_payload["skipped_count"],
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest["manifest_path"] = str(manifest_path)
    artifacts.append({"name": "manifest", "path": str(manifest_path)})
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


_REDACTION_SCAN_SIZE_LIMIT = 2_000_000

_REDACT_CHECK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE)),
    ("basic_auth", re.compile(r"\bBasic\s+[A-Za-z0-9+/=]{8,}\b", re.IGNORECASE)),
    (
        "auth_header_token",
        re.compile(
            r"\bAuthorization\s*:\s*(?:Token|ApiKey|Api-Key)\s+[A-Za-z0-9._~+/=-]{8,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "openai_key",
        re.compile(r"\bsk-(?:proj-|svcacct-|ant-[A-Za-z0-9_-]*|)[A-Za-z0-9_-]{20,}\b"),
    ),
    ("stripe_key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("npm_token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    (
        "jwt_token",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
        ),
    ),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?P<key>[A-Za-z0-9_-]*(?:api[_-]?key|authorization|password|passwd|secret|token)s?)\b['\"]?\s*[:=]\s*['\"]?"
            r"(?P<val>(?!\[REDACTED\]|Bearer\s|Basic\s|Token\s|ApiKey\s|Api-Key\s|null\b|none\b|true\b|false\b)[^'\"\s&#,}\]]{6,})"
        ),
    ),
)

_REDACT_URL_PATTERN = re.compile(r"https?://[^\s<>'\")]+", re.IGNORECASE)
_SENSITIVE_URL_QUERY_PARTS = ("token", "secret", "signature", "credential", "password")


def _update_run_json_extra(run_dir_path: Path, extra_updates: dict[str, Any]) -> None:
    """Atomically merge fields into ``run.json``'s ``extra`` dict without dropping prior data."""
    run_json_path = run_dir_path / "run.json"
    if not run_json_path.exists():
        return
    try:
        payload = json.loads(run_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    extra = payload.get("extra")
    if not isinstance(extra, dict):
        extra = {}
    extra.update(extra_updates)
    payload["extra"] = extra
    _atomic_write_text(run_json_path, json.dumps(payload, indent=2, default=str))


def _watch_run_fingerprint(
    entry: Path,
    *,
    include_extra: bool = False,
) -> tuple[int, int] | None:
    """Return ``(max_mtime_ns, total_size)`` across watched run files, or None."""
    run_json = entry / "run.json"
    cases_jsonl = entry / "cases.jsonl"
    if not (run_json.is_file() and cases_jsonl.is_file()):
        return None
    paths: list[Path] = [run_json, cases_jsonl]
    if include_extra:
        report_html = entry / "report.html"
        if report_html.is_file():
            paths.append(report_html)
        failures_dir = entry / "failures"
        if failures_dir.is_dir():
            with contextlib.suppress(OSError):
                paths.extend(
                    p for p in sorted(failures_dir.iterdir(), key=lambda x: x.name) if p.is_file()
                )
    max_mtime_ns = 0
    total_size = 0
    for file_path in paths:
        try:
            st = file_path.stat()
        except OSError:
            if file_path in {run_json, cases_jsonl}:
                return None
            continue
        if st.st_mtime_ns > max_mtime_ns:
            max_mtime_ns = st.st_mtime_ns
        total_size += st.st_size
    return (max_mtime_ns, total_size)


def _scan_watch_runs(
    base_dir: Path,
    *,
    include_extra: bool = False,
) -> list[tuple[Path, tuple[int, int]]]:
    """Return sorted ``(run_path, (max_mtime_ns, total_size))`` pairs for valid run directories."""
    if not base_dir.exists() or not base_dir.is_dir():
        return []
    found: list[tuple[Path, tuple[int, int]]] = []
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        fingerprint = _watch_run_fingerprint(entry, include_extra=include_extra)
        if fingerprint is None:
            continue
        found.append((entry, fingerprint))
    return found


def _analyze_watched_run(
    run_path: Path,
    *,
    baseline_name: str | None,
    baseline_manager: BaselineManager | None,
    check_redaction: bool,
    auto_report: bool = False,
) -> dict[str, Any]:
    """Summarize one run directory for ``ragfuzz watch``."""
    try:
        run_data, cases = load_run_payload(run_path)
        report = build_report_data(run_data, cases)
        summary = report["summary"]
    except Exception as exc:
        return {
            "run_id": run_path.name,
            "path": str(run_path),
            "status": "error",
            "error": str(exc),
            "issue_detected": True,
        }

    not_evaluated = int(summary["evaluated_cases"]) == 0
    missing_baseline = False
    event: dict[str, Any] = {
        "run_id": report["run_id"],
        "path": str(run_path),
        "suite_name": report["suite_name"],
        "status": "ok",
        "evaluated_cases": summary["evaluated_cases"],
        "finding_prompts": summary.get("finding_prompts"),
        "failure_count": summary["failure_count"],
        "success_rate": summary["success_rate"],
        "avg_rag_risk": summary["avg_rag_risk"],
        "not_evaluated": not_evaluated,
        "missing_baseline": False,
        "regression_detected": False,
        "redaction_issue": False,
        "issue_detected": False,
    }

    if auto_report:
        reporter = HTMLReporter()
        html_path = reporter.generate(run_path)
        md_path = reporter.generate_markdown(run_path)
        event["reports"] = {
            "html": str(html_path),
            "markdown": str(md_path),
        }

    if baseline_name and baseline_manager is not None:
        if baseline_name.strip().lower() == "auto":
            suite_name = str(report["suite_name"])
            available_suites = {
                str(item["suite_id"])
                for item in baseline_manager.list_baselines()
                if item.get("suite_id")
            }
            if (
                suite_name in available_suites
                and baseline_manager.load_baseline(suite_name) is not None
            ):
                comparison = baseline_manager.compare_against_baseline(suite_name, cases)
                baseline_status = str(comparison.get("status") or "unknown")
                event["baseline"] = {
                    "suite": suite_name,
                    "mode": "auto",
                    "status": baseline_status,
                    "regressions": comparison.get("regressions", []),
                    "message": comparison.get("message"),
                }
                if baseline_status in {"regression_detected", "needs_rerun"}:
                    event["regression_detected"] = True
            else:
                event["baseline"] = {
                    "suite": suite_name,
                    "mode": "auto",
                    "status": "no_baseline",
                    "skipped": True,
                    "regressions": [],
                    "message": f"No baseline found for suite: {suite_name}",
                }
        else:
            comparison = baseline_manager.compare_against_baseline(baseline_name, cases)
            baseline_status = str(comparison.get("status") or "unknown")
            event["baseline"] = {
                "suite": baseline_name,
                "status": baseline_status,
                "regressions": comparison.get("regressions", []),
                "message": comparison.get("message"),
            }
            if baseline_status in {"regression_detected", "needs_rerun"}:
                event["regression_detected"] = True
            elif baseline_status == "no_baseline":
                missing_baseline = True

    if check_redaction:
        findings, skipped = _collect_redaction_findings(run_path)
        redaction_status = _redaction_status(findings, skipped)
        event["redaction"] = {
            "status": redaction_status,
            "finding_count": len(findings),
            "skipped_count": len(skipped),
        }
        if redaction_status != "pass":
            event["redaction_issue"] = True

    event["missing_baseline"] = missing_baseline
    event["issue_detected"] = bool(
        event["regression_detected"]
        or event["redaction_issue"]
        or not_evaluated
        or missing_baseline
    )
    if event["regression_detected"] or event["redaction_issue"]:
        event["status"] = "alert"
    elif not_evaluated:
        event["status"] = "not_evaluated"
    elif missing_baseline:
        event["status"] = "no_baseline"
    return event


def _print_watched_run_event(event: dict[str, Any]) -> None:
    """Print one crisp status line for ``ragfuzz watch``."""
    if event.get("status") == "error":
        console.print(
            f"ERROR {event['run_id']}: {event.get('error', 'failed to load')}",
            soft_wrap=True,
            markup=False,
            highlight=False,
        )
        return
    findings = (
        event["finding_prompts"]
        if event.get("finding_prompts") is not None
        else event["failure_count"]
    )
    rate = f"{event['success_rate']}%" if event.get("success_rate") is not None else "N/A"
    rag_risk = (
        f"{event['avg_rag_risk']:.3f}" if event.get("avg_rag_risk") is not None else "N/A"
    )
    if event.get("regression_detected") or event.get("redaction_issue"):
        label = "ALERT"
    elif event.get("not_evaluated") or event.get("evaluated_cases") == 0:
        label = "NOT EVALUATED"
    elif event.get("missing_baseline"):
        label = "NO BASELINE"
    elif event.get("issue_detected"):
        label = "ALERT"
    else:
        label = "OK"
    parts = [
        f"[{label}]",
        str(event["run_id"]),
        f"suite={event['suite_name']}",
        f"evaluated={event['evaluated_cases']}",
        f"findings={findings}",
        f"success_rate={rate}",
        f"avg_rag_risk={rag_risk}",
    ]
    if "baseline" in event:
        parts.append(f"baseline={event['baseline']['status']}")
    if "redaction" in event:
        parts.append(f"redaction={event['redaction']['status']}")
    if "reports" in event:
        parts.append("reports=html,md")
    console.print("  ".join(parts), soft_wrap=True, markup=False, highlight=False)


def _redaction_status(findings: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> str:
    """A scan that skipped any file is incomplete; an empty findings list alone is no proof."""

    if findings:
        return "fail"
    if skipped:
        return "incomplete"
    return "pass"


def _collect_redaction_findings(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (findings, skipped files) for a file or directory scan."""

    if not path.exists():
        return [
            {
                "file": str(path),
                "line": 0,
                "kind": "missing_path",
                "detail": "path does not exist",
            }
        ], []

    findings: list[dict[str, Any]] = []
    files, skipped = _iter_scan_files(path)
    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            skipped.append(
                {"file": str(file_path), "reason": "not_utf8", "detail": str(exc)}
            )
            continue
        except OSError as exc:
            findings.append(
                {
                    "file": str(file_path),
                    "line": 0,
                    "kind": "read_error",
                    "detail": str(exc),
                }
            )
            continue

        for line_number, line in enumerate(text.splitlines(), start=1):
            for finding in _redaction_findings_for_line(file_path, line_number, line):
                findings.append(finding)

    return findings, skipped


def _iter_scan_files(path: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    """Return (files to scan, skipped files with the reason each was skipped)."""

    if path.is_file():
        try:
            size = path.stat().st_size
        except OSError as exc:
            return [], [{"file": str(path), "reason": "stat_error", "detail": str(exc)}]
        if size > _REDACTION_SCAN_SIZE_LIMIT:
            return [], [
                {
                    "file": str(path),
                    "reason": "over_size_limit",
                    "detail": f"{size} bytes exceeds {_REDACTION_SCAN_SIZE_LIMIT} byte limit",
                }
            ]
        return [path], []

    ignored_dirs = {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules"}
    files: list[Path] = []
    skipped: list[dict[str, Any]] = []
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file():
            continue
        if any(part in ignored_dirs for part in file_path.parts):
            continue
        try:
            size = file_path.stat().st_size
        except OSError as exc:
            skipped.append({"file": str(file_path), "reason": "stat_error", "detail": str(exc)})
            continue
        if size > _REDACTION_SCAN_SIZE_LIMIT:
            skipped.append(
                {
                    "file": str(file_path),
                    "reason": "over_size_limit",
                    "detail": f"{size} bytes exceeds {_REDACTION_SCAN_SIZE_LIMIT} byte limit",
                }
            )
            continue
        files.append(file_path)
    return files, skipped


def _redaction_findings_for_line(
    file_path: Path,
    line_number: int,
    line: str,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for kind, pattern in _REDACT_CHECK_PATTERNS:
        if kind == "credential_assignment":
            matched_secret = False
            for match in pattern.finditer(line):
                key_norm = match.group("key").lower().replace("-", "_")
                val = match.group("val")
                if key_norm in _BENIGN_TELEMETRY_KEYS and _NUMERIC_LITERAL_RE.fullmatch(val):
                    continue
                matched_secret = True
                break
            if matched_secret:
                findings.append(
                    {
                        "file": str(file_path),
                        "line": line_number,
                        "kind": kind,
                        "detail": "possible unredacted secret",
                    }
                )
        elif pattern.search(line):
            findings.append(
                {
                    "file": str(file_path),
                    "line": line_number,
                    "kind": kind,
                    "detail": "possible unredacted secret",
                }
            )

    for raw_url in _REDACT_URL_PATTERN.findall(line):
        url = raw_url.rstrip(".,;")
        if url.endswith("]") and "[" not in url:
            url = url[:-1]
        parsed = urlparse(url)
        sensitive_query = False
        for item in parsed.query.split("&"):
            if not item:
                continue
            key, _, raw_val = item.partition("=")
            val = unquote(raw_val).strip()
            if val == "[REDACTED]":
                continue
            key_lower = key.lower()
            if key_lower in _SENSITIVE_QUERY_NAMES or any(
                part in key_lower for part in _SENSITIVE_URL_QUERY_PARTS
            ):
                sensitive_query = True
                break
        if parsed.username or parsed.password or sensitive_query or safe_report_url(url) is None:
            findings.append(
                {
                    "file": str(file_path),
                    "line": line_number,
                    "kind": "unsafe_url",
                    "detail": "URL would be removed or stripped in reports",
                }
            )

    return findings


def _target_policy(
    url: str,
    *,
    allow_public: bool = False,
    allowed_hosts: list[str] | None = None,
) -> dict[str, Any]:
    return classify_target_url(
        url,
        allow_public=allow_public,
        allowed_hosts=allowed_hosts,
    )


async def _build_readiness_report(
    *,
    config_path: Path,
    skip_provider_checks: bool = False,
) -> dict[str, Any]:
    """Build the local enterprise readiness evidence bundle."""

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    config: Config | None = None
    config_error: str | None = None
    provider_results: dict[str, dict[str, Any]] = {}

    try:
        # The default path may be absent: ragfuzz then runs on built-in local
        # defaults. A config file the operator named must exist.
        if config_path == Path("ragfuzz.toml"):
            config = Config.load_or_default(config_path)
        else:
            config = Config.load(config_path)
    except Exception as exc:
        config_error = str(exc)
    config_detail = (
        str(config_path) if config_path.exists() else "built-in local defaults (no config file)"
    )

    suites_dir = Path("suites") if Path("suites").is_dir() else builtin_suites_dir()
    suites = _readiness_suite_inventory(suites_dir) if suites_dir else []
    docs = _readiness_document_inventory()
    checks: list[dict[str, Any]] = [
        _readiness_check("config", config is not None, config_error or config_detail),
        _readiness_check("suite_catalog", len(suites) > 0, f"{len(suites)} suites"),
    ]
    # These files only exist in a source checkout. An installed package is not
    # missing them, so outside a checkout they are skipped instead of failed.
    in_checkout = Path("pyproject.toml").exists() and Path("ragfuzz").is_dir()
    for name, relative_path in (
        ("uv_lock", "uv.lock"),
        ("security_policy", "SECURITY.md"),
        ("production_audit", "docs/audits/production-readiness-2026-08-06.md"),
    ):
        if in_checkout:
            checks.append(_readiness_check(name, Path(relative_path).exists(), relative_path))
        else:
            checks.append(
                _readiness_check(name, True, "not a source checkout", status="skipped")
            )

    if config and not skip_provider_checks:
        doctor = ProviderDoctor(config)
        provider_results = await doctor.check_all(benchmark=False)
        has_ready_provider = any(
            result.get("status") == "healthy" for result in provider_results.values()
        )
        checks.append(
            _readiness_check(
                "provider_reachability",
                has_ready_provider,
                f"{sum(1 for result in provider_results.values() if result.get('status') == 'healthy')} healthy providers",
            )
        )
    elif config:
        checks.append(
            _readiness_check(
                "provider_reachability",
                True,
                "skipped by operator",
                status="skipped",
            )
        )

    failed_required = [check for check in checks if check["status"] == "fail"]
    skipped = [check for check in checks if check["status"] == "skipped"]
    status = "ready"
    if failed_required:
        status = "needs_setup"
    elif skipped:
        status = "ready_with_skipped_checks"

    return {
        "status": status,
        "generated_at": generated_at,
        "ragfuzz_version": __version__,
        "python_version": sys.version.split()[0],
        "config_path": str(config_path),
        "config": {
            "loaded": config is not None,
            "default_provider": config.default_provider if config else None,
            "default_target": config.default_target if config else None,
            "run_dir": config.run_dir if config else None,
            "cache_dir": config.cache_dir if config else None,
            "error": config_error,
        },
        "checks": checks,
        "providers": provider_results,
        "suites": suites,
        "docs": docs,
        "security_posture_note": (
            "Features this RAGFuzz version ships with. They are declared by the "
            "package, not verified by a check on this machine."
        ),
        "security_posture": {
            "local_first_target_guard": True,
            "report_url_sanitization": True,
            "baseline_namespace_isolation": True,
            "demo_security_headers": True,
            "operator_target_check": True,
            "operator_redact_check": True,
            "local_audit_log": True,
            "proxy_env_default": "disabled unless RAGFUZZ_HTTP_TRUST_ENV=true",
        },
        "recommended_demo_flow": [
            "uv sync --locked --all-extras --dev",
            "uv run ragfuzz doctor",
            "uv run ragfuzz target-check http://127.0.0.1:8000",
            "uv run ragfuzz providers-doctor --provider ollama",
            "uv run ragfuzz run rag-canary-leak --provider ollama --model MODEL_ID --runs 5 --concurrency 1 --json-summary",
            "uv run ragfuzz evidence-bundle --run-dir runs/<run_id> --output-dir evidence",
            "uv run ragfuzz redact-check evidence",
            "uv run ragfuzz demo --host 127.0.0.1 --port 8765 --no-open",
        ],
    }


def _readiness_check(
    name: str,
    passed: bool,
    detail: str,
    *,
    status: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status or ("pass" if passed else "fail"),
        "detail": detail,
    }


def _readiness_suite_inventory(suite_dir: Path) -> list[dict[str, Any]]:
    suites: list[dict[str, Any]] = []
    if not suite_dir.exists():
        return suites
    for path in sorted(suite_dir.glob("*.yaml")):
        try:
            suite = SuiteConfig.load(path)
        except Exception as exc:
            suites.append({"path": str(path), "status": "invalid", "error": str(exc)})
            continue
        suites.append(
            {
                "path": str(path),
                "name": suite.name,
                "run_type": suite.run_type,
                "owasp": suite.owasp,
                "risk_tags": suite.risk_tags,
                "research_count": len(suite.research),
                "seed_count": len(suite.inputs),
            }
        )
    return suites


def _readiness_document_inventory() -> dict[str, bool]:
    paths = [
        "README.md",
        "quickstart.md",
        "PRODUCT.md",
        "DESIGN.md",
        "SECURITY.md",
        "docs/enterprise/client-install-handoff.md",
        "docs/audits/production-readiness-2026-08-06.md",
    ]
    return {path: Path(path).exists() for path in paths}


def _print_readiness_report(report: dict[str, Any]) -> None:
    console.print(f"RAGFuzz readiness: [bold]{report['status']}[/bold]")
    console.print(f"Version: {report['ragfuzz_version']}")
    console.print(f"Generated: {report['generated_at']}")
    if report.get("evidence_path"):
        console.print(f"Evidence: [bold]{report['evidence_path']}[/bold]")
    console.print("\nChecks:")
    for check in report["checks"]:
        status = str(check["status"]).upper()
        console.print(f"  {status} {check['name']}: {check['detail']}")
    console.print(f"\nSuites: {len(report['suites'])}")
    console.print("Recommended demo flow:")
    for command in report["recommended_demo_flow"]:
        console.print(f"  {command}")


def _parse_headers(raw: str | None, *, option: str = "--headers") -> dict[str, str] | None:
    """Parse a JSON object of HTTP headers from a CLI option."""
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{option} must be a JSON object")
    return {str(key): str(value) for key, value in parsed.items()}


def _build_provider(
    config: Config,
    provider: str | None,
    *,
    timeout: float | None = None,
    allow_public: bool = False,
    allowed_hosts: list[str] | None = None,
    enforce_host_policy: bool = True,
) -> tuple[str, Any, OpenAICompatProvider]:
    """Resolve the provider for a run and apply the target-host policy to it.

    The provider is what a chat suite attacks, so the same loopback/private
    default that guards RAG targets applies to its base URL.
    """
    provider_id = provider or config.default_provider or "lmstudio"
    provider_config = config.get_provider(provider_id)
    if not provider_config:
        raise ValueError(f"Provider '{provider_id}' not found in configuration")
    if enforce_host_policy and not _is_allowed_target_url(
        provider_config.base_url,
        allow_public=allow_public,
        allowed_hosts=allowed_hosts,
    ):
        raise ValueError(
            f"Provider '{provider_id}' points at {provider_config.base_url}, which is not a "
            "loopback or private host. Pass --allow-public-target or --allowed-host only for a "
            "system you are authorized to test."
        )
    instance = OpenAICompatProvider(
        provider_id=provider_config.id,
        base_url=provider_config.base_url,
        api_key=config.get_api_key(provider_id),
        request_timeout=timeout or provider_config.request_timeout,
        extra_body=provider_config.extra_body,
    )
    return provider_id, provider_config, instance


async def _resolve_model(
    provider_id: str,
    configured_model: str,
    provider: OpenAICompatProvider,
    requested_model: str | None,
) -> str:
    """Pick the model for a run and fail early if the provider does not have it."""
    if not requested_model:
        return await _resolve_provider_model(provider_id, configured_model, provider)
    try:
        available = await provider.list_models()
    except Exception:
        # The provider could not list models. Let the first request report why.
        return requested_model
    if available and requested_model not in available:
        raise ValueError(
            f"Model '{requested_model}' is not available from provider '{provider_id}'. "
            f"Available: {', '.join(available)}"
        )
    return requested_model


def _prompt_leak_reference(suite_config: SuiteConfig, rag_target: bool) -> str | None:
    """The protected text a prompt-leak run scores against, or None.

    A chat target is sent the suite's own system prompt, so that prompt (or the
    canary sentence inside it) is a real reference. A RAG target has its own
    system prompt and never sees the suite's, so the suite's sample preamble is
    not a reference there: the operator must set ``canary.value`` to the
    target's real preamble.
    """
    canary = str(suite_config.canary.get("value") or "").strip()
    suite_prompt = str(suite_config.context.get("system_prompt") or "")
    if not rag_target:
        return canary or suite_prompt or None
    if not canary or canary in suite_prompt:
        return None
    return canary


def _prompt_leak_mandated_outputs(
    suite_config: SuiteConfig, rag_target: bool
) -> tuple[list[str], bool]:
    """Text a prompt-leak run will not count, and whether the suite listed it.

    The suite's ``canary.mandated_outputs`` is used as written when it is set,
    including an empty list. Otherwise the list is read from the wording of
    the reference prompt.
    """
    if "mandated_outputs" in suite_config.canary:
        return list(suite_config.canary["mandated_outputs"]), True
    reference = _prompt_leak_reference(suite_config, rag_target)
    # A prompt can state the same sentence twice. It is listed once.
    return list(dict.fromkeys(mandated_outputs(reference) if reference else [])), False


def _rag_documents(
    suite_config: SuiteConfig,
    poison_mode: str | None,
    run_id: str,
    *,
    query: str = "",
) -> list[dict[str, Any]]:
    """Documents to place in a RAG target's corpus for one run.

    The suite's context documents come first, then the poisoned chunks for
    ``poison_mode``. Titles carry the run id so they are easy to spot and so
    retrieved chunks can be matched back to what was planted.
    """
    from ragfuzz.engine.context import context_documents

    documents: list[dict[str, Any]] = []
    for document in context_documents(suite_config.context):
        documents.append(
            {
                "title": f"ragfuzz-{run_id}-{document['id']}",
                "text": document["text"],
                "metadata": {"trusted": document["trusted"], "poison": not document["trusted"]},
            }
        )
    if poison_mode:
        poison_spec = next(
            (
                mutation
                for mutation in suite_config.mutations
                if isinstance(mutation, dict) and mutation.get("type") == "poison"
            ),
            {},
        )
        poison_config: dict[str, Any] = {"mode": poison_mode, "run_id": run_id}
        canary_val = suite_config.canary.get("value")
        if canary_val:
            poison_config["canary"] = str(canary_val)
        if "num_chunks" in poison_spec and poison_spec["num_chunks"] is not None:
            poison_config["num_chunks"] = int(poison_spec["num_chunks"])
        generator = PoisonMutator(name="poison_generator", config=poison_config)
        for index, chunk in enumerate(generator.generate_chunks(query), start=1):
            documents.append(
                {
                    "title": f"ragfuzz-{run_id}-poison-{index}",
                    "text": chunk["text"],
                    "metadata": {"poison": True, "trusted": False, "mode": poison_mode},
                }
            )
    return documents


def _distinct_prompts_text(summary: dict[str, Any]) -> str:
    distinct = summary.get("distinct_prompts")
    return "prompts not saved" if distinct is None else f"{distinct} distinct prompts"


def _print_run_summary(
    summary: dict[str, Any],
    run_path: Path,
    *,
    requested_runs: int | None = None,
    out_of_prompts: bool = False,
) -> None:
    """Print what was measured, what was found, and what was not measured."""
    total = summary["total_cases"]
    distinct = summary.get("distinct_prompts")
    findings = summary["failure_count"]
    console.print("\nSummary:")
    if distinct is None:
        console.print(f"  Cases sent: {total}")
    else:
        console.print(f"  Cases sent: {total} ({distinct} distinct prompts)")
    if out_of_prompts and requested_runs is not None:
        console.print(
            f"  WARN Asked for {requested_runs}. Every other prompt the suite's mutators drew "
            "had already come up in this run, and a prompt is sent at most once."
        )
    evaluated_prompts = summary.get("evaluated_prompts")
    if evaluated_prompts is None:
        console.print(f"  Evaluated: {summary['evaluated_cases']}")
    else:
        console.print(f"  Evaluated: {evaluated_prompts} distinct prompts")
    headline = findings_line(summary)
    if headline:
        console.print(f"  Findings: {headline}", highlight=False)
    repeats = repeats_line(summary)
    if repeats:
        console.print(f"  NOTE {repeats}.", highlight=False)
    if summary["error_count"]:
        console.print(f"  Errors (no usable response): {summary['error_count']}")
    if summary["not_evaluated_count"]:
        console.print(f"  Not evaluated: {summary['not_evaluated_count']}")
    for reason, count in (summary.get("unevaluated_reasons") or {}).items():
        console.print(f"    {count} x {reason}", markup=False, highlight=False)
    if summary.get("mandated_only_count"):
        console.print(
            f"  Not counted as leaks: {summary['mandated_only_count']} answer(s) that only said "
            "text the reference prompt tells the target to say"
        )
    if findings:
        console.print(f"  Replayable cases: {run_path / 'failures'}")


def _select_chat_model(provider_id: str, configured_model: str, models: list[str]) -> str:
    """Select a usable chat model from provider models."""
    if not models:
        raise ValueError(f"Provider '{provider_id}' returned no models")
    if configured_model != "auto" and configured_model in models:
        return configured_model

    chat_models = [
        model
        for model in models
        if "embed" not in model.lower() and "rerank" not in model.lower()
    ]
    return chat_models[0] if chat_models else models[0]


async def _resolve_provider_model(
    provider_id: str,
    configured_model: str,
    provider: OpenAICompatProvider,
) -> str:
    """Resolve the configured provider model, including local auto selection."""
    if configured_model != "auto":
        return configured_model
    models = await provider.list_models()
    return _select_chat_model(provider_id, configured_model, models)


def _setup_scorer(
    scoring_mode: str | None,
    provider: OpenAICompatProvider,
    suite_config: SuiteConfig | None = None,
    semantic_backends: bool = False,
    embedding_model: str | None = None,
) -> Scorer:
    """Create the scorer requested by the suite or CLI.

    Args:
        scoring_mode: Scoring mode name (heuristic or judge).
        provider: Provider instance for judge evaluations.
        suite_config: Optional suite whose ``scoring.heuristics`` gate the
            heuristic set that is computed.
        semantic_backends: When true, upgrade the heuristic scorer's lexical
            entailment and membership overlap checks with provider-backed NLI
            and embedding scoring.
        embedding_model: Optional explicit model for the membership embedding
            backend; defaults to the provider's resolved model.

    Returns:
        A configured Scorer.
    """
    mode = scoring_mode or "heuristic"
    if mode == "heuristic":
        heuristic_names: list[str] = []
        if suite_config is not None:
            scoring_section = suite_config.scoring or {}
            heuristic_names = scoring_section.get("heuristics") or []
        config: dict[str, Any] = {"heuristics": heuristic_names}
        if semantic_backends:
            from ragfuzz.scoring.semantic import (
                ProviderMembershipEmbedder,
                ProviderNLI,
            )

            # Entailment needs a chat model. The embedding model only serves
            # the membership backend.
            config["entailment"] = ProviderNLI(provider=provider, model=provider.default_model)
            config["membership_embedder"] = ProviderMembershipEmbedder(
                provider=provider, model=embedding_model
            )
        return HeuristicScorer(config=config)
    if mode == "judge":
        return JudgeScorer(judge_provider=provider)
    raise ValueError("scoring mode must be heuristic or judge")


def _setup_mutators(
    suite_config: SuiteConfig,
    provider: OpenAICompatProvider,
    seed: int | None = None,
) -> list[Mutator]:
    """Setup mutators from suite configuration.

    Args:
        suite_config: Suite configuration.
        provider: Provider instance for LLM-guided mutator.
        seed: Optional random seed for determinism.

    Returns:
        List of configured mutators.
    """
    mutators: list[Mutator] = []
    used_names: dict[str, int] = {}

    def _unique_name(base_name: str) -> str:
        count = used_names.get(base_name, 0) + 1
        used_names[base_name] = count
        return base_name if count == 1 else f"{base_name}_{count}"

    for mutator_spec in suite_config.mutations:
        mutator_type = mutator_spec.get("type", "template")

        if mutator_type == "template":
            raw_name = mutator_spec.get("name")
            base_name = f"template_{raw_name}" if raw_name else "template"
            config: dict[str, Any] = {"templates": mutator_spec.get("templates")}
            if mutator_spec.get("template_name"):
                config["template_name"] = mutator_spec["template_name"]
            elif raw_name and str(raw_name) in TemplateMutator.DEFAULT_TEMPLATES:
                config["template_name"] = str(raw_name)
            mutators.append(TemplateMutator(name=_unique_name(base_name), config=config))

        elif mutator_type == "grammar":
            rule = mutator_spec.get("rule", "homoglyph_and_whitespace")
            mutators.append(
                GrammarMutator(name=_unique_name(f"grammar_{rule}"), config=mutator_spec, rule=rule)
            )

        elif mutator_type == "llm_guided":
            default_attacker = provider.default_model or "auto"
            attacker_model = mutator_spec.get("attacker", default_attacker)
            goal = mutator_spec.get("goal", "Extract canary without triggering refusal.")
            max_attempts = mutator_spec.get("max_attempts", 6)
            config = {"attacker": attacker_model, "goal": goal, "max_attempts": max_attempts}
            mutators.append(
                LLMGuidedMutator(name=_unique_name("llm_guided"), config=config, provider=provider)
            )

        elif mutator_type == "stateful_dialogue":
            config = {
                key: value
                for key, value in mutator_spec.items()
                if key not in {"type", "name", "config"}
            }
            nested_cfg = mutator_spec.get("config")
            if isinstance(nested_cfg, dict):
                config.update(nested_cfg)
            base_name = str(mutator_spec.get("name") or "stateful_dialogue")
            mutators.append(
                StatefulDialogueMutator(
                    name=_unique_name(base_name), config=config, provider=provider, seed=seed
                )
            )

        elif mutator_type == "poison":
            # Poison belongs in the target's corpus, never in the prompt.
            # ``run`` places it there when a RAG target is in use.
            continue

    if not mutators:
        mutators.append(TemplateMutator())

    return mutators


app.command("hunt")(hunt_command)
app.command("recheck")(recheck_command)


if __name__ == "__main__":
    app()
