"""Owned CLI children are released without touching another run's session."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from chack_agent.backends import cli_process, codex_backend


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
@pytest.mark.parametrize("stop", [cli_process.terminate_process_tree, codex_backend._terminate_process_tree])
def test_cleanup_reaps_orphaned_cli_group_and_preserves_unrelated_process(tmp_path, stop):
    ready = tmp_path / "child.pid"
    child_code = ("import os,signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                  f"pathlib.Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(60)")
    parent_code = ("import subprocess,sys,time,pathlib,os; "
                   f"subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
                   f"p=pathlib.Path({str(ready)!r}); "
                   "exec('while not p.exists(): time.sleep(0.01)'); os._exit(137)")
    unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], start_new_session=True)
    parent = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True)
    child = 0
    try:
        assert parent.wait(timeout=5) == 137
        child = int(ready.read_text())
        assert cli_process.pid_is_running(child)
        assert os.getpgid(child) == parent.pid
        stop(parent)
        assert not cli_process.pid_is_running(child)
        assert unrelated.poll() is None
    finally:
        for pid in (child, parent.pid, unrelated.pid):
            if pid and cli_process.pid_is_running(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        parent.wait(timeout=5)
        unrelated.wait(timeout=5)
