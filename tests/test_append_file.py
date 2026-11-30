"""Tests for the ``append_file`` MCP tool (append text to the end of a file).

The tool adds a UTF-8 string to the end of a file, creating it (and any missing
parent directories) when needed, without rewriting the existing contents. These
tests exercise the service directly (fast, deterministic) and the full MCP
round-trip over the in-memory transport.

Run:
    .venv/bin/python -m pytest tests/test_append_file.py -q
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


def _append(service, **kwargs):
    return anyio.run(lambda: service.append_file(**kwargs))


# ---------------------------------------------------------------------------
# Direct service tests
# ---------------------------------------------------------------------------
def test_append_to_existing_file(service):
    path = _make(service, "log.txt", "line1\n")
    res = _append(service, path="log.txt", content="line2\n")
    assert _read(path) == "line1\nline2\n"
    assert res["path"] == path
    assert res["bytes_appended"] == len("line2\n".encode("utf-8"))
    assert res["bytes"] == len(b"line1\nline2\n")
    assert res["created"] is False


def test_append_does_not_truncate(service):
    path = _make(service, "keep.txt", "AAAA\nBBBB\n")
    _append(service, path="keep.txt", content="CCCC\n")
    assert _read(path) == "AAAA\nBBBB\nCCCC\n"


def test_append_creates_missing_file_by_default(service):
    path = os.path.join(service.cfg.cwd, "new.txt")
    res = _append(service, path="new.txt", content="first\n")
    assert os.path.isfile(path)
    assert _read(path) == "first\n"
    assert res["created"] is True
    assert res["bytes"] == len(b"first\n")


def test_append_creates_missing_parent_dirs(service):
    path = os.path.join(service.cfg.cwd, "a", "b", "c.txt")
    _append(service, path="a/b/c.txt", content="deep\n")
    assert _read(path) == "deep\n"


def test_create_false_on_missing_file_is_error(service):
    with pytest.raises(FileNotFoundError):
        _append(service, path="ghost.txt", content="x", create=False)
    assert not os.path.exists(os.path.join(service.cfg.cwd, "ghost.txt"))


def test_create_false_on_existing_file_works(service):
    path = _make(service, "existing.txt", "a\n")
    res = _append(service, path="existing.txt", content="b\n", create=False)
    assert _read(path) == "a\nb\n"
    assert res["created"] is False


def test_empty_content_creates_empty_file(service):
    path = os.path.join(service.cfg.cwd, "empty.txt")
    res = _append(service, path="empty.txt", content="")
    assert os.path.isfile(path)
    assert _read(path) == ""
    assert res["bytes_appended"] == 0
    assert res["bytes"] == 0
    assert res["created"] is True


def test_empty_content_on_existing_file_is_noop(service):
    path = _make(service, "same.txt", "content\n")
    res = _append(service, path="same.txt", content="")
    assert _read(path) == "content\n"
    assert res["bytes_appended"] == 0
    assert res["created"] is False


def test_directory_is_rejected(service):
    os.makedirs(os.path.join(service.cfg.cwd, "adir"))
    with pytest.raises(IsADirectoryError):
        _append(service, path="adir", content="x")


def test_multiple_appends_accumulate(service):
    path = os.path.join(service.cfg.cwd, "seq.txt")
    for i in range(5):
        _append(service, path="seq.txt", content=f"{i}\n")
    assert _read(path) == "0\n1\n2\n3\n4\n"


def test_unicode_content_round_trips(service):
    path = os.path.join(service.cfg.cwd, "u.txt")
    _append(service, path="u.txt", content="héllo ")
    _append(service, path="u.txt", content="wörld 🌍\n")
    assert _read(path) == "héllo wörld 🌍\n"


def test_preserves_existing_file_mode(service):
    if os.name == "nt":
        pytest.skip("POSIX permissions only")
    path = _make(service, "sh.sh", "#!/bin/sh\n", mode=0o750)
    _append(service, path="sh.sh", content="echo hi\n")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o750
    assert _read(path) == "#!/bin/sh\necho hi\n"


def test_no_temp_files_left_behind(service):
    _make(service, "clean.txt", "x\n")
    _append(service, path="clean.txt", content="y\n")
    leftovers = [n for n in os.listdir(service.cfg.cwd) if ".part" in n]
    assert leftovers == []


def test_relative_path_resolves_against_cwd(service):
    _append(service, path="sub/dir/m.txt", content="hi\n")
    res = _append(service, path="sub/dir/m.txt", content="bye\n")
    assert res["path"] == os.path.join(service.cfg.cwd, "sub", "dir", "m.txt")
    assert _read(res["path"]) == "hi\nbye\n"


def test_appended_content_hash_matches_file_sha256(service):
    path = _make(service, "h.txt", "start\n")
    _append(service, path="h.txt", content="more\n")
    res = anyio.run(lambda: service.file_sha256("h.txt"))
    with open(path, "rb") as fh:
        assert res["sha256"] == hashlib.sha256(fh.read()).hexdigest()
    assert res["bytes"] == len(b"start\nmore\n")


# ---------------------------------------------------------------------------
# MCP round-trip
# ---------------------------------------------------------------------------
def test_mcp_append_file_roundtrip(service):
    path = _make(service, "net.txt", "header\n")
    server = srv.build_server(service)

    async def scenario():
        async with create_connected_server_and_client_session(server, raise_exceptions=False) as client:
            return await client.call_tool(
                "append_file",
                {"path": "net.txt", "content": "footer\n"},
            )

    res = anyio.run(scenario)
    meta = res.structuredContent
    assert meta is not None
    assert meta["bytes_appended"] == len(b"footer\n")
    assert meta["created"] is False
    assert _read(path) == "header\nfooter\n"


def test_mcp_append_file_creates_and_reports(service):
    path = os.path.join(service.cfg.cwd, "created.txt")
    server = srv.build_server(service)

    async def scenario():
        async with create_connected_server_and_client_session(server, raise_exceptions=False) as client:
            return await client.call_tool(
                "append_file",
                {"path": "created.txt", "content": "hello\n"},
            )

    res = anyio.run(scenario)
    assert res.isError is False
    assert res.structuredContent["created"] is True
    assert _read(path) == "hello\n"


def test_mcp_append_file_error_is_reported(service):
    _make(service, "net2.txt", "keep\n")
    server = srv.build_server(service)

    async def scenario():
        async with create_connected_server_and_client_session(server, raise_exceptions=False) as client:
            return await client.call_tool(
                "append_file",
                {"path": "does-not-exist.txt", "content": "x", "create": False},
            )

    res = anyio.run(scenario)
    assert res.isError is True
    # The unrelated existing file must be untouched.
    assert _read(os.path.join(service.cfg.cwd, "net2.txt")) == "keep\n"
