"""Gemini CLI runs as one process under a bounded V8 heap and delivers all it prints."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from chack_agent.backends.gemini_cli_backend import (
    DEFAULT_GEMINI_CLI_HEAP_MB,
    GEMINI_CLI_HEAP_ENV,
    bound_node_heap,
    prepare_node_env,
)


def test_default_limit_and_no_relaunch():
    env = {"NODE_OPTIONS": "--enable-source-maps"}
    bound_node_heap(env)
    assert env["GEMINI_CLI_NO_RELAUNCH"] == "true"
    assert env["NODE_OPTIONS"] == f"--enable-source-maps --max-old-space-size={DEFAULT_GEMINI_CLI_HEAP_MB}"


def test_configured_limit():
    env = {GEMINI_CLI_HEAP_ENV: "1024"}
    bound_node_heap(env)
    assert env["NODE_OPTIONS"] == "--max-old-space-size=1024"


def test_caller_heap_limit_wins():
    env = {"NODE_OPTIONS": "--max-old-space-size=4096"}
    bound_node_heap(env)
    assert env["NODE_OPTIONS"] == "--max-old-space-size=4096"
    assert env["GEMINI_CLI_NO_RELAUNCH"] == "true"


def test_zero_keeps_cli_sizing():
    env = {GEMINI_CLI_HEAP_ENV: "0"}
    bound_node_heap(env)
    assert "NODE_OPTIONS" not in env and "GEMINI_CLI_NO_RELAUNCH" not in env


def test_invalid_value_uses_default():
    env = {GEMINI_CLI_HEAP_ENV: "lots"}
    bound_node_heap(env)
    assert env["NODE_OPTIONS"] == f"--max-old-space-size={DEFAULT_GEMINI_CLI_HEAP_MB}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_node_applies_the_limit():
    env = {**os.environ}
    env.pop("NODE_OPTIONS", None)
    bound_node_heap(env)
    limit = subprocess.run(
        ["node", "-e", "console.log(Math.round(require('v8').getHeapStatistics().heap_size_limit / 1048576))"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    # V8 adds its young generation to the old-space limit.
    assert DEFAULT_GEMINI_CLI_HEAP_MB <= int(limit) < DEFAULT_GEMINI_CLI_HEAP_MB + 256


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_output_above_the_pipe_size_survives_an_immediate_exit():
    env = {**os.environ}
    env.pop("NODE_OPTIONS", None)
    prepare_node_env(env)
    printed = subprocess.run(
        ["node", "-e", "process.stdout.write('x'.repeat(1000000)); process.stdout.write('end'); process.exit(0)"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert printed.stdout == "x" * 1_000_000 + "end"
    assert printed.stderr == ""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize(
    "caller_options",
    [None, "", "--no-warnings", '--max-old-space-size=1024 --title="a b\'c%20"'],
)
def test_commands_the_cli_starts_see_the_callers_node_options(caller_options):
    env = {**os.environ}
    env.pop("NODE_OPTIONS", None)
    if caller_options is not None:
        env["NODE_OPTIONS"] = caller_options
    prepare_node_env(env)
    script = (
        "const own = Math.round(require('v8').getHeapStatistics().heap_size_limit / 1048576);"
        "const child = require('child_process').execFileSync(process.argv[1],"
        "['-c', 'import json, os; print(json.dumps(os.environ.get(\"NODE_OPTIONS\")))']);"
        "console.log(JSON.stringify([own, JSON.parse(child)]))"
    )
    own_heap, inherited = json.loads(subprocess.run(
        ["node", "-e", script, sys.executable], env=env, capture_output=True, text=True, check=True,
    ).stdout)
    limit = 1024 if "1024" in (caller_options or "") else DEFAULT_GEMINI_CLI_HEAP_MB
    assert limit <= own_heap < limit + 256
    assert inherited == caller_options
