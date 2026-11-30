"""Tests for the ``edit_file`` MCP tool (exact-string find-and-replace).

The tool edits an existing UTF-8 text file by replacing an exact ``old_string``
with ``new_string`` in a single atomic write. These tests exercise the service
directly (fast, deterministic) and the full MCP round-trip over the in-memory
transport.

Run:
    .venv/bin/python -m pytest tests/test_edit_file.py -q
"""

from __future__ import annotations

import hashlib
import os
import stat

import anyio
import pytest

import mcp_shell_server as srv
from mcp.shared.memory import create_connected_server_and_client_session


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def cfg(tmp_path):
    return srv.Config(cwd=str(tmp_path), cleanup_interval_seconds=0.0)


@pytest.fixture()
def service(cfg):
    svc = srv.ShellService(cfg)
    yield svc
    svc.shutdown()


def _make(service, name: str, text: str, mode: int | None = None) -> str:
    path = os.path.join(service.cfg.cwd, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    if mode is not None:
        os.chmod(path, mode)
    return path


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _edit(service, **kwargs):
    return anyio.run(lambda: service.edit_file(**kwargs))


# ---------------------------------------------------------------------------
# Direct service tests
# ---------------------------------------------------------------------------
def test_basic_unique_replace(service):
    path = _make(service, "a.txt", "hello world\n")
    res = _edit(service, path="a.txt", old_string="world", new_string="there")
    assert res["replacements"] == 1
    assert res["dry_run"] is False
    assert _read(path) == "hello there\n"
    assert res["bytes"] == len("hello there\n".encode("utf-8"))
    assert res["sha256"] == hashlib.sha256(b"hello there\n").hexdigest()
    assert res["old_sha256"] == hashlib.sha256(b"hello world\n").hexdigest()
    assert res["path"] == path


def test_multiline_replace(service):
    path = _make(service, "b.py", "def f():\n    return 1\n")
    _edit(service, path="b.py", old_string="def f():\n    return 1", new_string="def f():\n    return 2")
    assert _read(path) == "def f():\n    return 2\n"


def test_empty_new_string_deletes(service):
    path = _make(service, "c.txt", "keep REMOVE keep\n")
    _edit(service, path="c.txt", old_string="REMOVE ", new_string="")
    assert _read(path) == "keep keep\n"


def test_missing_file(service):
    with pytest.raises(FileNotFoundError):
        _edit(service, path="nope.txt", old_string="x", new_string="y")


def test_directory_is_rejected(service):
    os.makedirs(os.path.join(service.cfg.cwd, "adir"))
    with pytest.raises((FileNotFoundError, IsADirectoryError)):
        _edit(service, path="adir", old_string="x", new_string="y")


def test_old_string_not_found(service):
    _make(service, "d.txt", "abc\n")
    with pytest.raises(ValueError, match="not found"):
        _edit(service, path="d.txt", old_string="zzz", new_string="y")


def test_ambiguous_match_is_refused(service):
    path = _make(service, "e.txt", "x\nx\nx\n")
    with pytest.raises(ValueError, match="occurs 3 times"):
        _edit(service, path="e.txt", old_string="x", new_string="y")
    # Nothing may have been written.
    assert _read(path) == "x\nx\nx\n"


def test_replace_all(service):
    path = _make(service, "f.txt", "x\nx\nx\n")
    res = _edit(service, path="f.txt", old_string="x", new_string="y", replace_all=True)
    assert res["replacements"] == 3
    assert _read(path) == "y\ny\ny\n"


def test_identical_strings_rejected(service):
    _make(service, "g.txt", "abc\n")
    with pytest.raises(ValueError, match="identical"):
        _edit(service, path="g.txt", old_string="abc", new_string="abc")


def test_empty_old_string_rejected(service):
    _make(service, "h.txt", "abc\n")
    with pytest.raises(ValueError, match="non-empty"):
        _edit(service, path="h.txt", old_string="", new_string="z")


def test_non_utf8_file_rejected(service):
    path = os.path.join(service.cfg.cwd, "bin.dat")
    with open(path, "wb") as fh:
        fh.write(b"\xff\xfe\x00\x01binary")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        _edit(service, path="bin.dat", old_string="x", new_string="y")


def test_expected_sha256_guard(service):
    path = _make(service, "i.txt", "hello\n")
    good = hashlib.sha256(b"hello\n").hexdigest()
    # Correct hash succeeds.
    _edit(service, path="i.txt", old_string="hello", new_string="world", expected_sha256=good)
    assert _read(path) == "world\n"
    # Wrong hash is refused and the file is untouched.
    with pytest.raises(ValueError, match="sha256 mismatch"):
        _edit(service, path="i.txt", old_string="world", new_string="nope", expected_sha256=good)
    assert _read(path) == "world\n"


def test_dry_run_reports_diff_without_writing(service):
    path = _make(service, "j.txt", "line1\nline2\n")
    res = _edit(service, path="j.txt", old_string="line2", new_string="LINE2", dry_run=True)
    assert res["dry_run"] is True
    assert res["replacements"] == 1
    assert "-line2" in res["diff"] and "+LINE2" in res["diff"]
    assert res["sha256"] == hashlib.sha256(b"line1\nline2\n").hexdigest()
    # File must be untouched, and no temp file left behind.
    assert _read(path) == "line1\nline2\n"
    assert not os.path.exists(path + ".part-edit")


def test_preserves_file_mode(service):
    if os.name == "nt":
        pytest.skip("POSIX permissions only")
    path = _make(service, "k.sh", "#!/bin/sh\necho hi\n", mode=0o750)
    _edit(service, path="k.sh", old_string="hi", new_string="bye")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o750
    assert _read(path) == "#!/bin/sh\necho bye\n"


def test_no_temp_file_left_after_success(service):
    path = _make(service, "l.txt", "abc\n")
    _edit(service, path="l.txt", old_string="abc", new_string="xyz")
    assert os.path.exists(path)
    assert not os.path.exists(path + ".part-edit")


def test_relative_path_resolves_against_cwd(service):
    _make(service, "sub/m.txt", "old\n")
    res = _edit(service, path="sub/m.txt", old_string="old", new_string="new")
    assert res["path"] == os.path.join(service.cfg.cwd, "sub", "m.txt")
    assert _read(res["path"]) == "new\n"


# ---------------------------------------------------------------------------
# MCP round-trip
# ---------------------------------------------------------------------------
def test_mcp_edit_file_roundtrip(service):
    path = _make(service, "net.txt", "alpha beta gamma\n")
    server = srv.build_server(service)

    async def scenario():
        async with create_connected_server_and_client_session(server, raise_exceptions=False) as client:
            return await client.call_tool(
                "edit_file",
                {"path": "net.txt", "old_string": "beta", "new_string": "BETA"},
            )

    res = anyio.run(scenario)
    meta = res.structuredContent
    assert meta is not None
    assert meta["replacements"] == 1
    assert meta["dry_run"] is False
    assert _read(path) == "alpha BETA gamma\n"


def test_mcp_edit_file_error_is_reported(service):
    _make(service, "net2.txt", "alpha\n")
    server = srv.build_server(service)

    async def scenario():
        async with create_connected_server_and_client_session(server, raise_exceptions=False) as client:
            return await client.call_tool(
                "edit_file",
                {"path": "net2.txt", "old_string": "does-not-exist", "new_string": "x"},
            )

    res = anyio.run(scenario)
    assert res.isError is True
    # The file must be unchanged after a failed edit.
    assert _read(os.path.join(service.cfg.cwd, "net2.txt")) == "alpha\n"
