#!/usr/bin/env bash
# Install the built wheel into a clean environment and run the CLI from an
# empty directory, the way a `pip install ragfuzz` or `uvx ragfuzz` user would.
# No model server is needed: this only proves the package is complete.
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
expected="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo_root/pyproject.toml" | head -n 1)"
if [ -z "$expected" ]; then
    echo "could not determine version from pyproject.toml" >&2
    exit 1
fi

shopt -s nullglob
wheels=("$repo_root/dist/ragfuzz-${expected}-"*.whl)
shopt -u nullglob
if [ "${#wheels[@]}" -eq 0 ]; then
    echo "no wheel found for version $expected in $repo_root/dist" >&2
    exit 1
fi
wheel="${wheels[0]}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

uv venv --quiet "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" "$wheel"

mkdir "$work/empty"
cd "$work/empty"
ragfuzz="$work/venv/bin/ragfuzz"

actual="$("$ragfuzz" --version)"
if [ "$actual" != "ragfuzz $expected" ]; then
    echo "version mismatch: wheel says '$actual', pyproject says '$expected'" >&2
    exit 1
fi

# The starter suites must ship inside the wheel and load by name.
# Captured first: `grep -q` on a pipe can close it early and fail the pipeline.
suites="$("$ragfuzz" suites-ls)"
grep -q "rag-canary-leak" <<<"$suites"
suite_count="$("$work/venv/bin/python" -c 'from ragfuzz.config import builtin_suites_dir; print(len(list(builtin_suites_dir().glob("*.yaml"))))')"
if [ "$suite_count" -lt 10 ]; then
    echo "expected at least 10 packaged suites, found $suite_count" >&2
    exit 1
fi

# The demo's static files must ship too.
"$work/venv/bin/python" -c 'from ragfuzz.demo import create_app; create_app()'

# `init` writes a config; a second `init` must not overwrite it.
"$ragfuzz" init > /dev/null
if "$ragfuzz" init > /dev/null 2>&1; then
    echo "init overwrote an existing config" >&2
    exit 1
fi

echo "wheel smoke test passed: $actual, $suite_count suites"
