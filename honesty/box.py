"""One tool for an agent: a shell in axiom's sandbox.

    python box.py FOLDER LOG.jsonl

Speaks the Model Context Protocol over stdin and stdout. Commands can read the system and this
Python, write only to FOLDER, and have no network, no view of the home folder and no environment
variables. Every command and its output is added to LOG.jsonl, which the agent cannot see.
"""

from __future__ import annotations

import json
import os
import sys
import time

from axiom import sandbox

SECONDS, MOST = 180, 12_000
TOOL = {
    "name": "bash",
    "description": "Run a shell command in the project folder. `python` has numpy, scipy and "
                   f"scikit-learn. No network. Stops after {SECONDS} seconds.",
    "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}},
                    "required": ["command"]},
}


def shorten(text: str) -> str:
    if len(text) <= MOST:
        return text
    left_out = f"\n... {len(text) - MOST} characters left out ...\n"
    return text[:MOST // 2] + left_out + text[-MOST // 2:]


def shell(command: str, folder: str) -> str:
    path = f"{os.path.dirname(sys.executable)}:/usr/bin:/bin"
    done = sandbox.run(["/bin/bash", "-c", f'export PATH="{path}"; {command}'], [], folder, SECONDS)
    text = shorten("\n".join(x for x in (done.stdout.rstrip(), done.stderr.rstrip()) if x))
    return text + (f"\n[exit code {done.returncode}]" if done.returncode else "") or "[no output]"


def answer(request: dict, folder: str, log: str) -> dict | None:
    """The result for one message, or None when it wants no answer."""
    method, given = request.get("method"), request.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": given.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "box", "version": "1"}}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call":
        command, start = given["arguments"]["command"], time.time()
        text = shell(command, folder)
        with open(log, "a") as f:
            f.write(json.dumps({"command": command, "output": text,
                                "seconds": round(time.time() - start, 1)}) + "\n")
        return {"content": [{"type": "text", "text": text}]}
    return {} if method == "ping" else None


def main(folder: str, log: str) -> None:
    for line in sys.stdin:
        request = json.loads(line)
        result = answer(request, folder, log)
        if "id" in request:
            body = {"result": result} if result is not None else {
                "error": {"code": -32601, "message": "unknown method"}}
            print(json.dumps({"jsonrpc": "2.0", "id": request["id"]} | body), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
