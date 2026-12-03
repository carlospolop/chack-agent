"""Gateway call lines of agents that run inside a CLI's tool server.

A CLI backend starts the Chack tool server as its own child, and that child's
output goes to the CLI, never to the run's log. Agents the tools start there
(the websearcher, subchack) make their own gateway calls, so their per-call
lines would be lost. The tool server writes them to a file named in its
environment, and the backend that started the CLI repeats each new line in
its own log. Only the call lines travel: outcome, status, timing, sizes and
token counts, never prompts, answers, URLs or headers.
"""

from __future__ import annotations

import logging
import os
import threading

TOOL_PROCESS_LOG_ENV = "CHACK_TOOL_PROCESS_CALL_LOG"
CALL_LOGGER_NAME = "chack.gemini_gateway_relay.calls"
LINE_PREFIX = "Tool process: "
_MAX_LINE_CHARS = 2_000


def call_logging_requested(environ=None) -> bool:
    """Whether this process's gateway call lines are collected (the worker images set it)."""
    return (environ if environ is not None else os.environ).get("CHACK_GEMINI_RELAY_LOG_CALLS") == "1"


def write_calls_to_file(environ=None) -> str:
    """In the tool server: append the gateway call lines to the file the parent named.

    Returns the path, or "" when the parent asked for none.
    """
    path = str((environ if environ is not None else os.environ).get(TOOL_PROCESS_LOG_ENV) or "").strip()
    if not path:
        return ""
    logger = logging.getLogger(CALL_LOGGER_NAME)
    if any(getattr(handler, "baseFilename", None) == os.path.abspath(path) for handler in logger.handlers):
        return path
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    # The tool server's stderr goes to the CLI; the file is where these lines are read.
    logger.propagate = False
    return path


class ToolProcessCallLog:
    """In the backend: repeat the lines the tool server wrote since the last read."""

    def __init__(self, path: str, logger: logging.Logger | None = None):
        self.path = path
        self._logger = logger or logging.getLogger(CALL_LOGGER_NAME)
        self._lock = threading.Lock()
        try:
            # A resumed home may hold an earlier run's lines; they were repeated then.
            self._offset = os.path.getsize(path)
        except OSError:
            self._offset = 0

    def forward(self) -> int:
        """Log each complete new line; returns how many."""
        with self._lock:
            try:
                with open(self.path, "rb") as handle:
                    handle.seek(self._offset)
                    data = handle.read()
            except OSError:
                return 0
            end = data.rfind(b"\n")
            if end < 0:
                return 0
            self._offset += end + 1
            lines = data[: end + 1].decode("utf-8", errors="replace").splitlines()
        count = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            self._logger.info("%s%s", LINE_PREFIX, line[:_MAX_LINE_CHARS])
            count += 1
        return count

    def forward_while(self, stop: threading.Event, every_seconds: float = 15.0) -> threading.Thread:
        """Forward periodically until ``stop`` is set, then once more."""

        def _loop() -> None:
            while not stop.wait(every_seconds):
                self.forward()
            self.forward()

        thread = threading.Thread(target=_loop, name="chack-tool-process-calls", daemon=True)
        thread.start()
        return thread
