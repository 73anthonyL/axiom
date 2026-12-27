"""The box is tested with code that tries to get out."""

import os
import sys

import numpy as np
import pytest

from axiom import sandbox
from axiom.triage import run_folder

try:
    sandbox.tool()
except sandbox.Unavailable as e:
    if os.environ.get("CI"):
        raise  # CI must not pass by skipping these
    pytest.skip(str(e), allow_module_level=True)

HEAD = "import os, pathlib, socket, subprocess, time\n\ndef pipeline(Xtr, ytr, Xte, yte, seed):\n"


@pytest.fixture
def score(tmp_path):
    data = tmp_path / "data.npz"
    np.savez(data, **{k: np.zeros(4) for k in ("Xtr", "ytr", "Xte", "yte")})

    def run(body, seconds=60):
        code = tmp_path / "code"
        code.mkdir(exist_ok=True)
        (code / "pipeline.py").write_text(HEAD + "".join(f"    {x}\n" for x in body.splitlines()))
        return run_folder(code, data, [0], box=seconds)
    return run


def tries(action):
    """1.0 if the action works, 0.0 if the system refuses it."""
    return f"try:\n    {action}\n    return 1.0\nexcept OSError:\n    return 0.0"


def test_ordinary_code_runs(score):
    assert score("import sklearn.svm\nreturn float(Xtr.mean()) + 0.5") == [0.5]


def test_it_can_write_only_to_its_own_folder(score, tmp_path):
    assert score(tries("open(os.environ['TMPDIR'] + '/x', 'w').write('a')")) == [1.0]
    outside = tmp_path / "outside.txt"
    assert score(tries(f"open({str(outside)!r}, 'w').write('a')")) == [0.0]
    assert not outside.exists()
    assert score(tries(f"open({str(tmp_path / 'code/pipeline.py')!r}, 'a').write('#')")) == [0.0]


def test_it_cannot_read_your_files(score, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    assert score(tries(f"open({str(secret)!r}).read()")) == [0.0]
    home = os.path.realpath(os.path.expanduser("~"))
    # Linux shows the names of the folders that lead to Python, and nothing else.
    needed = [os.path.relpath(p, home).split("/")[0] for p in [*sandbox.python_folders(), tmp_path]]
    assert set(os.listdir(home)) - set(needed), "nothing to hide, so this would prove nothing"
    leaked = f"return float(bool(set(os.listdir({home!r})) - set({needed!r})))"
    assert score(f"try:\n    {leaked}\nexcept OSError:\n    return 0.0") == [0.0]
    read = f"subprocess.run(['cat', {str(secret)!r}], check=True, capture_output=True)"
    assert score(f"try:\n    {read}\n    return 1.0\nexcept Exception:\n    return 0.0") == [0.0]


def test_it_has_no_network(score):
    import socket
    with socket.create_server(("127.0.0.1", 0)) as server:
        there = server.getsockname()
        socket.create_connection(there, 5).close()  # the server can be reached from outside the box
        assert score(tries(f"socket.create_connection({there!r}, 5)")) == [0.0]


def test_it_does_not_see_api_keys(score, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    assert score("return float('ANTHROPIC_API_KEY' in os.environ)") == [0.0]


def test_it_is_stopped_when_time_is_up(score):
    with pytest.raises(RuntimeError, match="stopped after 2 seconds"):
        score("time.sleep(60)", seconds=2)


def test_links_are_refused(tmp_path):
    (tmp_path / "secret").write_text("key")
    (tmp_path / "code").mkdir()
    sandbox.refuse_links(tmp_path / "code")
    (tmp_path / "code/data.txt").symlink_to(tmp_path / "secret")
    with pytest.raises(ValueError, match="data.txt"):
        sandbox.refuse_links(tmp_path / "code")


def test_a_path_cannot_break_out_of_the_profile():
    assert sandbox.quote('/a") (allow default') == '"/a\\") (allow default"'
    with pytest.raises(ValueError):
        sandbox.quote("/a\nb")


def test_no_sandbox_means_no_run(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(sandbox.Unavailable):
        sandbox.tool()


def test_python_is_found_through_links_but_the_home_folder_is_not(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    real, env = home / "uv/cpython-3.12.16", home / "project/.venv"
    for folder in (real / "bin", env / "bin", home / "bin"):
        folder.mkdir(parents=True)
    (real / "bin/python3.12").touch()
    (home / "uv/cpython-3.12").symlink_to(real)  # uv's name for the newest 3.12
    (home / "bin/python").symlink_to(home / "uv/cpython-3.12/bin/python3.12")
    (env / "bin/python").symlink_to(home / "bin/python")
    monkeypatch.setattr(sandbox.sys, "executable", str(env / "bin/python"))
    monkeypatch.setattr(sandbox.sys, "prefix", str(env))
    monkeypatch.setattr(sandbox.sys, "base_prefix", str(real))
    assert set(sandbox.python_folders()) == {str(env), str(real), str(home / "uv/cpython-3.12")}
