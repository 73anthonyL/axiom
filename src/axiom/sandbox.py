"""Run someone else's code without giving it your files or the network.

macOS: sandbox-exec, which ships with the system. Linux: bubblewrap (the `bwrap` package).

The code can read the system, this Python environment and the files it is given. It can write to one
temporary folder. It cannot open a network connection or read your home folder, and it does not see
your environment variables, so API keys stay outside.

What this does not do: limit memory or disk use, or stop code that attacks the operating system
itself. It is a guard against careless and ordinary hostile code, not a virtual machine.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

SYSTEM = {"darwin": ["/usr", "/bin", "/sbin", "/System", "/Library", "/opt/homebrew",
                     "/private/etc", "/private/var/db", "/dev"],
          "linux": ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt"]}
PROFILE = """(version 1)
(deny default)
(import "system.sb")
(deny network*)
(allow process-exec process-fork sysctl-read ipc-posix-sem file-read-metadata)
(allow signal (target same-sandbox))
(allow file-read* (literal "/") {readable})
(allow file-write* (subpath {tmp}))
"""


class Unavailable(RuntimeError):
    """This machine has no supported sandbox."""


def tool() -> str:
    """The sandbox program for this machine."""
    name = {"darwin": "sandbox-exec", "linux": "bwrap"}.get(sys.platform)
    found = name and shutil.which(name)
    if not found:
        raise Unavailable("no sandbox here: axiom uses sandbox-exec on macOS and bubblewrap "
                          "(`apt install bubblewrap`) on Linux")
    return found


def check() -> None:
    """Start the box once, because having the program does not mean that it is allowed to work."""
    with tempfile.TemporaryDirectory() as tmp:
        done = run([sys.executable, "-c", "print('in')"], [], tmp, 60)
    if done.stdout.strip() != "in":
        raise Unavailable(f"the sandbox does not start: {done.stderr.strip()[-300:]}")


def python_folders() -> list[str]:
    """What this interpreter needs to start: the environment and the Python it was made from, under
    every name that leads there. uv, for example, starts Python through a linked folder that
    `sys.base_prefix` does not mention. A folder that is not this Python is never added, because a
    link in ~/bin would otherwise open the whole home folder."""
    names = [p for x in (sys.prefix, sys.base_prefix) for p in (x, os.path.realpath(x))]
    real, step = {os.path.realpath(x) for x in names}, sys.executable
    while os.path.islink(step):
        step = os.path.normpath(os.path.join(os.path.dirname(step), os.readlink(step)))
        folder = os.path.dirname(os.path.dirname(step))
        if os.path.realpath(folder) in real:
            names.append(folder)
    return list(dict.fromkeys(names))


def environment(tmp) -> dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "HOME": str(tmp), "TMPDIR": str(tmp), "LANG": "C.UTF-8",
            "OMP_NUM_THREADS": "1"}


def boxed(command: list[str], readable, tmp) -> list[str]:
    """`command`, wrapped so that it can read only the system and `readable`, and write to `tmp`."""
    program, tmp = tool(), os.path.realpath(tmp)
    paths = python_folders() + [os.path.realpath(p) for p in readable]
    if sys.platform == "darwin":
        quoted = [f"(subpath {quote(p)})" for p in [*SYSTEM["darwin"], *paths, tmp]]
        return [program, "-p", PROFILE.format(readable=" ".join(quoted), tmp=quote(tmp)), *command]
    binds = [x for p in SYSTEM["linux"] for x in ("--ro-bind-try", p, p)]
    given = [x for p in paths for x in ("--ro-bind", p, p)]
    return [program, "--unshare-all", "--die-with-parent", "--new-session", *binds,
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", *given, "--bind", tmp, tmp,
            # Around these, bwrap builds empty folders in memory. Nothing should be written there.
            "--remount-ro", "/tmp", "--remount-ro", "/", "--chdir", tmp, *command]


def quote(path: str) -> str:
    """A path as a string of the profile language."""
    if any(ord(c) < 32 for c in path):
        raise ValueError(f"control character in path {path!r}")
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run(command: list[str], readable, tmp, timeout: float) -> subprocess.CompletedProcess:
    """Run `command` in the box. Whatever it started is killed when the time is up."""
    p = subprocess.Popen(boxed(command, readable, tmp), stdout=subprocess.PIPE, cwd=tmp, text=True,
                         stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, env=environment(tmp),
                         start_new_session=True)
    late = ""
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill(p.pid)
        out, err = p.communicate()
        late = f"\nstopped after {timeout:g} seconds"
    kill(p.pid)  # anything it left running in the background
    return subprocess.CompletedProcess(command, p.returncode, out, err + late)


def kill(group: int) -> None:
    try:
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # nothing left to kill


def refuse_links(folder) -> None:
    """A link in the code folder could point at a private file, which would then be copied, shown to
    the reader or readable in the box."""
    links = [p for p in Path(folder).rglob("*") if p.is_symlink()]
    if links or Path(folder).is_symlink():
        raise ValueError(f"{folder} contains links, which are not followed: "
                         f"{', '.join(p.name for p in links[:5]) or folder}")
