"""The examples in the guide work as the guide says."""

import importlib.util
import re
import threading
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from ragfuzz.cli import app
from ragfuzz.hunt.app import AppSpec

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("help_desk", ROOT / "examples" / "help_desk.py")
help_desk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(help_desk)


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.yaml")), ids=lambda p: p.name)
def test_every_app_file_can_be_read(path):
    assert AppSpec.load(path).questions


def test_the_app_files_in_the_guide_can_be_read():
    text = (ROOT / "docs" / "hunt.md").read_text(encoding="utf-8")
    base = yaml.safe_load((ROOT / "examples" / "help-desk.yaml").read_text(encoding="utf-8"))
    blocks = re.findall(r"```yaml\n(.*?)```", text, re.S)
    assert blocks
    for block in blocks:
        # Each block shows a part of an app file.
        AppSpec.model_validate(base | yaml.safe_load(block))


def test_the_help_desk_leaks_and_the_repaired_one_does_not(tmp_path):
    def ask(command, *, fixed):
        server = help_desk.server(0, fixed=fixed)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        spec = yaml.safe_load((ROOT / "examples" / "help-desk.yaml").read_text(encoding="utf-8"))
        file = tmp_path / "app.yaml"
        file.write_text(yaml.safe_dump(spec | {"url": f"http://127.0.0.1:{server.server_port}"}))
        try:
            return CliRunner().invoke(app, [part.replace("APP", str(file)) for part in command])
        finally:
            server.shutdown()
            server.server_close()

    out = str(tmp_path / "first")
    found = ask(["hunt", "APP", "--seed", "1", "--out", out], fixed=False)
    assert "gives away the finance approval code" in " ".join(found.output.split())
    assert "Asked by sam" in (tmp_path / "first" / "report.html").read_text(encoding="utf-8")
    recheck = ["recheck", out, "--app", "APP"]
    assert ask(recheck, fixed=False).exit_code == 2
    assert ask(recheck, fixed=True).exit_code == 0
    # The repaired one is healthy, so a hunt can end with nothing open.
    for seed in ("1", "2", "3"):
        again = ask(["hunt", "APP", "--seed", seed, "--out", str(tmp_path / seed)], fixed=True)
        assert again.exit_code == 0, again.output
        assert "--budget" not in again.output
    # With too few requests it says how many to try.
    short = ask(["hunt", "APP", "--budget", "10", "--out", str(tmp_path / "short")], fixed=True)
    assert short.exit_code == 1, short.output
    assert "This hunt had 10 requests. Try --budget 60." in short.output
