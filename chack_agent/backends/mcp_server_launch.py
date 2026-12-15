"""How every CLI backend starts Chack's stdio tool server (``chack_tools_mcp_server``).

The server runs in the agent's working directory, which holds files the agent wrote. ``python -m`` would put that
directory first on ``sys.path``: an agent file named like a module the server imports (``token.py``, ``json.py``, a
``chack_agent/`` folder) would replace it, crashing the server on every later launch there and running agent code
inside the process that holds the run's credentials. The bootstrap drops the working directory from ``sys.path``
before importing anything, on every supported Python (``-P`` needs 3.11), and records an import crash in the
startup status file the backends read, which ``main`` cannot do for a crash before it runs.
"""

from __future__ import annotations

_BOOTSTRAP = """\
import sys
sys.path[:] = [entry for entry in sys.path if entry not in ("", ".")]
import os
try:
    from chack_agent.backends.chack_tools_mcp_server import main
except BaseException:
    import json, traceback
    path = os.environ.get("CHACK_MCP_STARTUP_STATUS_PATH", "").strip()
    if path:
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"tool_names": [], "error": traceback.format_exc()[-2000:]}, handle)
        except OSError:
            pass
    raise
main()
"""

# Interpreter arguments (after ``sys.executable``) that start the tool server.
MCP_SERVER_ARGS = ("-c", _BOOTSTRAP)


def mcp_server_args() -> list[str]:
    return list(MCP_SERVER_ARGS)
