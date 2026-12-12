#!/usr/bin/env python3
"""
mcp_shell_server.py — Standalone MCP server (Streamable HTTP transport) that
gives a connected agent the ability to execute shell commands on this host.

WHY THIS MATTERS (read before running):
  This server lets ANY client that can reach it (and pass the auth check)
  run arbitrary shell commands as the user running this process. That is
  extremely powerful and extremely dangerous if exposed beyond a trusted
  network. Defaults below are deliberately conservative:
    - Binds to 127.0.0.1 (localhost) unless you pass --host.
    - Requires a bearer token unless you pass --no-auth.
  If you expose this on a network (0.0.0.0, a tunnel, a public IP), put it
  behind a VPN/firewall and keep auth enabled. Don't run this as root.

ASYNC EXECUTION MODEL:
  Shell commands are *never* executed inline on the MCP request path. Every
  command is launched as a background job owned by a process-wide
  ``JobManager`` (independent of any MCP session). The tool handler then waits
  for at most ``wait_seconds`` (default/hard cap: 60s):

    * Commands that finish quickly (or within the wait window) return their
      stdout/stderr/exit code *as if* they were synchronous.
    * Commands still running when the wait window expires return a ``job_id``
      plus partial output/status. The process keeps running in the background
      and can be queried or terminated later.

  The handler only ever awaits a non-blocking event, and subprocess I/O is
  drained by dedicated threads, so the MCP server stays responsive no matter
  how long a command runs, and jobs survive MCP client disconnects / session
  teardown.

EXECUTION ORDER (race-condition control):
  Agents often issue several shell tool calls in one batch, and those calls may
  reach the server concurrently (or even out of order). The ``exec_order``
  parameter orders them:

    * ``-1`` (default) runs the command immediately, in parallel with everything
      else — the historical behavior.
    * ``1`` starts as soon as it is registered; ``2`` starts only after order
      ``1`` finishes; ``N`` waits for every registered order below ``N``.

  Ordering is process-wide (one chain for the whole server) and best-effort:
  a follower waits for a lower order that has not arrived yet only for
  ``sequence_register_timeout`` seconds, then proceeds so a mistyped/missing
  predecessor can never hang a call forever. A queued job is visible to
  ``get_job`` / ``terminate_job`` with status ``queued``; if ``wait_seconds``
  expires before it starts, the call returns that queued snapshot plus a
  ``job_id``. The chain resets automatically once all of its jobs finish, so a
  later turn can reuse ``exec_order=1`` for a fresh batch. Sequencing protects
  ordering, not correctness: a follower still runs after a predecessor that
  fails or times out.

Requires:
    pip install "mcp[cli]"

Run:
    python mcp_shell_server.py                       # localhost:8765, random token printed
    python mcp_shell_server.py --token mysecret       # fixed token
    python mcp_shell_server.py --host 0.0.0.0 --port 8765 --token mysecret
    python mcp_shell_server.py --no-auth              # NOT recommended
    python mcp_shell_server.py --allowed-host shell-mcp-proxy.example.com   # behind a proxy/tunnel
    python mcp_shell_server.py --log-level info        # log every tool call (default: warning)
    python mcp_shell_server.py --log-file /tmp/shell-mcp.log   # write logs to a file instead of stderr

Standalone binary:
    ./build.sh                                       # -> dist/mcp-shell-server (self-contained)
    ./build.sh --musl                                # -> dist/mcp-shell-server-static (fully static)
    ./build.sh --all                                 # build both
    ./dist/mcp-shell-server --host 0.0.0.0 --port 8765 --token mysecret
    The native binary bundles the Python interpreter and every dependency (mcp,
    starlette, uvicorn, anyio, httpx, pydantic, ...), so it runs on a compatible
    x86_64 Linux host with no Python, packages or source tree installed. The
    --musl target (built on Alpine via Docker) additionally produces a fully
    static statically-linked binary that runs on musl and glibc systems alike.
    Both keep the same CLI and endpoints.

Logging note: when the process is launched with a stderr pipe that nobody drains
(for example a notebook doing subprocess.Popen(..., stderr=PIPE)), routine
per-request logging would eventually fill the ~64 KB OS pipe buffer and block the
server. Logging therefore defaults to WARNING and is written through a bounded
queue on a background thread, so only startup lines, warnings and errors are
emitted and a stalled log consumer can never block requests. Use --log-level or
--log-file if you want more detail or a different destination.

The agent connects to:  http://<host>:<port>/mcp
with header:            Authorization: Bearer <token>   (unless --no-auth)

A browser upload page is served at the root:  http://<host>:<port>/
It uploads files to a folder the user picks (default: /kaggle/working/uploads,
override with --upload-dir). When the destination folder is missing the page
asks whether to create it recursively before uploading.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import codecs
import difflib
import hashlib
import json
import logging
import logging.handlers
import math
import os
import queue
import secrets
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import anyio

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, ImageContent, TextContent
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
#
# Two properties matter for reliability when this server is launched with a stderr
# (or stdout) pipe that nobody drains — the common notebook pattern
# ``subprocess.Popen(..., stderr=PIPE)``:
#
#   1. Routine per-request logging is NOT emitted by default. A single ordinary
#      request otherwise produces several INFO lines (our EXEC/JOB/UPLOAD lines,
#      the MCP SDK's "Processing request ..." line, and uvicorn's access line).
#      Over a long session those steadily fill the ~64 KB OS pipe buffer; once it
#      is full, any further write blocks.
#   2. Even when more verbose logging is enabled, a stalled log consumer must
#      never block the request path. Records therefore go through a bounded queue
#      to a background writer thread; if that consumer stalls, records are dropped
#      instead of blocking the event loop or the request handlers.
#
# So routine request/job lines go to ``req_log`` (suppressed unless --log-level
# opts in) while one-off startup lines, warnings and errors go to ``log`` and are
# always emitted. Third-party loggers (the MCP SDK, uvicorn, httpx) are gated by
# the root logger, which defaults to WARNING.
LOG_NAME = "mcp-shell-server"
REQUEST_LOG_NAME = f"{LOG_NAME}.requests"
DEFAULT_LOG_LEVEL = "warning"

_LOG_QUEUE_SIZE = 10_000
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
# Max characters for a single logged payload/message to prevent debug amplification.
_LOG_MAX_CHARS = 2048
# Third-party loggers that can be chatty or dump payloads. Gating them explicitly is
# belt-and-braces on top of the root logger level, which normally covers them.
_NOISY_LOGGERS = (
    "mcp",
    "mcp.server",
    "mcp.server.lowlevel.server",
    "mcp.server.streamable_http",
    "sse_starlette",
    "starlette",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "httpx",
    "httpcore",
)


def _clip_log_obj(obj: Any, limit: int = _LOG_MAX_CHARS) -> Any:
    if isinstance(obj, str):
        if len(obj) > limit:
            return f"{obj[:limit]}... [+{len(obj) - limit} chars clipped]"
        return obj
    if isinstance(obj, (bytes, bytearray)):
        if len(obj) > limit:
            head = obj[:limit].decode("utf-8", "replace")
            return f"{head}... [+{len(obj) - limit} bytes clipped]"
        return obj
    return obj


class _DropOnFullQueueHandler(logging.handlers.QueueHandler):
    def __init__(
        self,
        queue: queue.Queue,
        allow_payloads: bool = False,
        max_record_chars: int = _LOG_MAX_CHARS,
    ) -> None:
        super().__init__(queue)
        self.allow_payloads = allow_payloads
        self.max_record_chars = max_record_chars

    def filter(self, record: logging.LogRecord) -> bool:
        if not super().filter(record):
            return False
        # Prevent SSE chunk dumps from sse_starlette unless allow_payloads is explicitly enabled
        if not self.allow_payloads and record.name == "sse_starlette" and record.levelno <= logging.DEBUG:
            return False
        return True

    def enqueue(self, record: logging.LogRecord) -> None:
        if not self.allow_payloads:
            if isinstance(record.msg, (str, bytes)):
                record.msg = _clip_log_obj(record.msg, self.max_record_chars)
            if record.args:
                if isinstance(record.args, tuple):
                    record.args = tuple(_clip_log_obj(a, self.max_record_chars) for a in record.args)
                elif isinstance(record.args, dict):
                    record.args = {k: _clip_log_obj(v, self.max_record_chars) for k, v in record.args.items()}
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            pass  # a stalled log consumer must never block the event loop


def _resolve_log_level(value: object) -> int:
    """Map a level name, numeric level or ``None`` to a logging level (WARNING fallback)."""
    if isinstance(value, bool):  # bool is an int subclass; never a level
        return logging.WARNING
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        resolved = logging.getLevelName(value.strip().upper())
        if isinstance(resolved, int):
            return resolved
    return logging.WARNING


def _log_level_name(level: object) -> str:
    """Canonical lowercase level name (e.g. ``"warning"``) for a level value."""
    return logging.getLevelName(_resolve_log_level(level)).lower()


_log_listener: logging.handlers.QueueListener | None = None
_log_stream_handler: logging.Handler | None = None


def configure_logging(
    level: object = DEFAULT_LOG_LEVEL,
    log_file: str | None = None,
    sdk_debug: bool = False,
    debug_payloads: bool = False,
) -> logging.handlers.QueueListener:
    """Install queue-backed logging. Idempotent and safe to call repeatedly.

    ``level`` gates routine request/job and third-party (MCP SDK, uvicorn, httpx)
    logging; startup lines, warnings and errors are always emitted. ``log_file``
    sends records to a rotating file instead of stderr, which is useful when the
    process's stderr is not being drained.
    """
    global _log_listener, _log_stream_handler
    resolved = _resolve_log_level(level)

    # Replace any previous setup (module import, or an earlier CLI call).
    root = logging.getLogger()
    for existing in list(root.handlers):
        if isinstance(existing, _DropOnFullQueueHandler):
            root.removeHandler(existing)
    if _log_listener is not None:
        # Tolerate a listener that was already stopped (QueueListener.stop is not
        # idempotent) so configure_logging can be called any number of times.
        try:
            _log_listener.stop()
        except (AttributeError, RuntimeError):
            pass
        _log_listener = None
    if isinstance(_log_stream_handler, logging.FileHandler):
        # StreamHandler.close() would close sys.stderr, so only close real files.
        _log_stream_handler.close()
    _log_stream_handler = None

    if log_file:
        handler: logging.Handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5
        )
    else:
        handler = logging.StreamHandler()  # stderr
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))

    record_queue: queue.Queue = queue.Queue(maxsize=_LOG_QUEUE_SIZE)
    listener = logging.handlers.QueueListener(record_queue, handler)
    listener.start()  # daemon thread

    # The handler is the last hop, so it must not filter: verbosity is decided
    # entirely by logger levels above. That is what lets startup lines from
    # ``LOG_NAME`` through even when the routine/third-party gate stays at WARNING.
    queue_handler = _DropOnFullQueueHandler(record_queue, allow_payloads=debug_payloads)
    queue_handler.setLevel(logging.NOTSET)
    root.addHandler(queue_handler)

    # Gate third-party loggers: prevent debug/payload amplification by default
    root.setLevel(resolved)

    if resolved == logging.DEBUG:
        # User requested DEBUG for the server. Keep noisy third parties safe unless explicitly enabled:
        mcp_level = logging.DEBUG if sdk_debug else logging.INFO
        sse_level = logging.DEBUG if debug_payloads else logging.WARNING
        uvicorn_level = logging.INFO
        access_level = logging.WARNING
        http_level = logging.DEBUG if sdk_debug else logging.WARNING
    elif resolved == logging.INFO:
        mcp_level = logging.INFO
        sse_level = logging.WARNING
        uvicorn_level = logging.INFO
        access_level = logging.WARNING
        http_level = logging.WARNING
    else:  # WARNING or higher
        mcp_level = resolved
        sse_level = resolved
        uvicorn_level = resolved
        access_level = resolved
        http_level = resolved

    for name in ("mcp", "mcp.server", "mcp.server.lowlevel.server", "mcp.server.streamable_http"):
        logging.getLogger(name).setLevel(mcp_level)
    logging.getLogger("sse_starlette").setLevel(sse_level)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).setLevel(uvicorn_level)
    logging.getLogger("uvicorn.access").setLevel(access_level)
    for name in ("httpx", "httpcore", "starlette"):
        logging.getLogger(name).setLevel(http_level)

    # Startup/lifecycle shares the same sink but stays audible.
    logging.getLogger(LOG_NAME).setLevel(min(resolved, logging.INFO))
    # Routine per-request logging is opt-in.
    logging.getLogger(REQUEST_LOG_NAME).setLevel(resolved)

    _log_listener = listener
    _log_stream_handler = handler
    return listener


configure_logging(DEFAULT_LOG_LEVEL)
log = logging.getLogger(LOG_NAME)
# Routine per-request/job logging (suppressed unless --log-level enables it).
req_log = logging.getLogger(REQUEST_LOG_NAME)

# Commands can be huge (whole scripts); log only a prefix so logs stay small.
_LOG_COMMAND_MAX_CHARS = 300


def _clip(text: str, limit: int = _LOG_COMMAND_MAX_CHARS) -> str:
    return text if len(text) <= limit else f"{text[:limit]}... [+{len(text) - limit} chars]"

# How long a tool call may block before it hands back a background job. This is
# a hard cap and intentionally matches the "60 second" requirement.
MAX_SYNC_WAIT_SECONDS = 60.0

# There is no total file-size limit. Files move as a series of chunks, one MCP call
# each, so no single message holds the whole file. These caps bound each *call*
# (memory per request), not the file. The real ceiling is the disk.
UPLOAD_CHUNK_MAX_BYTES = 8 * 1024 * 1024
DOWNLOAD_CHUNK_MAX_BYTES = 8 * 1024 * 1024
# An upload that receives no chunk for this long is aborted and its temp file removed.
UPLOAD_IDLE_TIMEOUT_SECONDS = 24 * 3600.0
# Largest HTTP request body accepted: one base64 chunk plus JSON framing, with headroom.
MCP_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024
# Hard limit on any single git command run by git_push.
GIT_TIMEOUT_SECONDS = 300.0

# How often the async handler re-checks a job when the event-loop bridge is
# unavailable (non-asyncio backends). Only a fallback.
_POLL_INTERVAL_SECONDS = 0.02

# Default wait for a lower exec_order that has not registered yet. Bounds the
# "order=2 arrived before order=1" case so a missing predecessor cannot hang.
DEFAULT_SEQUENCE_REGISTER_TIMEOUT = 5.0

# Status strings for a job.
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_TIMEOUT = "timeout"
STATUS_TERMINATED = "terminated"

_TERMINAL_STATUSES = frozenset({STATUS_COMPLETED, STATUS_FAILED, STATUS_TIMEOUT, STATUS_TERMINATED})


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8765
    token: str | None = None
    no_auth: bool = False
    # Use stateless HTTP transport by default to avoid abandoned sessions over tunnels/proxies
    stateless_http: bool = True
    # Return standard application/json directly instead of SSE streaming
    json_response: bool = False
    # Explicit debug options (prevent debug/payload amplification by default)
    sdk_debug: bool = False
    debug_payloads: bool = False
    # How long a request waits for completion before returning a job handle.
    wait_seconds: float = MAX_SYNC_WAIT_SECONDS
    # Hard per-command execution limit. 0 == unlimited (do not kill long jobs).
    max_runtime_seconds: float = 0.0
    max_output_chars: int = 20_000
    # Completed jobs stay queryable for this long before being reaped.
    job_retention_seconds: float = 900.0
    # Upper bound on retained *completed* jobs (running jobs are always kept).
    max_jobs: int = 256
    # After the top-level shell exits, allow its pipes this long to drain before
    # force-abandoning any orphaned grandchildren that still hold them open.
    orphan_drain_grace: float = 1.0
    # How long an ordered command waits for a lower exec_order that has not been
    # registered yet (e.g. order=2 arriving before order=1). Bounds the wait so a
    # missing predecessor can never hang a call forever.
    sequence_register_timeout: float = DEFAULT_SEQUENCE_REGISTER_TIMEOUT
    # Background retention-reaper interval.
    cleanup_interval_seconds: float = 60.0
    cwd: str = field(default_factory=os.getcwd)
    allowed_hosts: tuple = ()
    # Default destination folder offered by the browser upload page at "/".
    upload_dir: str = "/kaggle/working/uploads"
    # Logging: routine request/job + third-party logging is gated by this level
    # (default WARNING, so the stderr pipe does not fill). Startup lines, warnings
    # and errors are always emitted regardless.
    log_level: str = DEFAULT_LOG_LEVEL
    # Optional rotating log file; when set, records go here instead of stderr.
    log_file: str | None = None


def _positive_float(value: Any, default: float) -> float:
    """Coerce ``value`` to a finite, non-negative float or return ``default``."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f) or f < 0:
        return default
    return f


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1, localhost only)")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p.add_argument("--token", default=None, help="Bearer token required in Authorization header")
    p.add_argument("--no-auth", action="store_true", help="Disable auth (NOT recommended)")
    p.add_argument(
        "--timeout",
        type=float,
        default=MAX_SYNC_WAIT_SECONDS,
        help=(
            "Seconds a command may run before the request returns a background "
            f"job handle instead of waiting (default: {MAX_SYNC_WAIT_SECONDS:g}, hard cap)."
        ),
    )
    p.add_argument(
        "--max-runtime",
        type=float,
        default=0.0,
        help="Hard execution limit in seconds; the process is killed when exceeded. 0 = unlimited (default: 0)",
    )
    p.add_argument(
        "--job-retention",
        type=float,
        default=900.0,
        help="Seconds a completed job remains queryable before cleanup (default: 900)",
    )
    p.add_argument("--max-jobs", type=int, default=256, help="Maximum completed jobs retained (default: 256)")
    p.add_argument(
        "--sequence-register-timeout",
        type=float,
        default=DEFAULT_SEQUENCE_REGISTER_TIMEOUT,
        help=(
            "Seconds an ordered command (exec_order >= 1) waits for a lower exec_order that "
            f"has not registered yet before proceeding (default: {DEFAULT_SEQUENCE_REGISTER_TIMEOUT:g})."
        ),
    )
    p.add_argument("--cwd", default=os.getcwd(), help="Working directory for executed commands")
    p.add_argument(
        "--upload-dir",
        default="/kaggle/working/uploads",
        help="Default destination folder shown by the browser upload page at / (default: /kaggle/working/uploads)",
    )
    p.add_argument("--allowed-host", action="append", default=[],
                   help="Extra Host header to accept when behind a proxy/tunnel, e.g. shell-mcp-proxy.example.com (repeatable)")
    p.add_argument(
        "--stateless",
        dest="stateless_http",
        action="store_true",
        default=True,
        help="Use stateless HTTP transport (default: True, avoids abandoned sessions over tunnels)",
    )
    p.add_argument(
        "--stateful",
        dest="stateless_http",
        action="store_false",
        help="Use stateful HTTP transport instead of stateless",
    )
    p.add_argument(
        "--no-stateless",
        dest="stateless_http",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--json-response",
        action="store_true",
        default=False,
        help="Return standard JSON responses instead of SSE streaming (default: False)",
    )
    p.add_argument(
        "--sdk-debug",
        action="store_true",
        default=False,
        help="Enable verbose MCP SDK debug logging (default: False, keeps SDK at safe levels)",
    )
    p.add_argument(
        "--debug-payloads",
        action="store_true",
        default=False,
        help="Allow logging of full message payloads and SSE chunks (default: False, prevents amplification)",
    )
    p.add_argument(
        "--log-level",
        default=DEFAULT_LOG_LEVEL,
        choices=["critical", "error", "warning", "info", "debug"],
        help=(
            "Verbosity of routine request/job logging (default: warning). At the default, "
            "only startup lines, warnings and errors are written, so a stderr pipe that is "
            "never drained does not fill up with access logs. Raise to 'info' to log every "
            "tool call; raise to 'debug' to also include third-party (MCP SDK/uvicorn/httpx) "
            "request logging."
        ),
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Write logs to this rotating file instead of stderr. Useful when stderr is not being drained.",
    )
    a = p.parse_args()

    cfg = Config(
        host=a.host,
        port=a.port,
        token=a.token,
        no_auth=a.no_auth,
        stateless_http=a.stateless_http,
        json_response=a.json_response,
        sdk_debug=a.sdk_debug,
        debug_payloads=a.debug_payloads,
        wait_seconds=_positive_float(a.timeout, MAX_SYNC_WAIT_SECONDS),
        max_runtime_seconds=_positive_float(a.max_runtime, 0.0),
        job_retention_seconds=_positive_float(a.job_retention, 900.0),
        max_jobs=a.max_jobs,
        sequence_register_timeout=_positive_float(a.sequence_register_timeout, DEFAULT_SEQUENCE_REGISTER_TIMEOUT),
        cwd=a.cwd,
        allowed_hosts=tuple(a.allowed_host),
        upload_dir=a.upload_dir,
        log_level=a.log_level,
        log_file=a.log_file,
    )
    if not cfg.no_auth and not cfg.token:
        cfg.token = secrets.token_urlsafe(24)
    return cfg


# --------------------------------------------------------------------------
# Job registry — one Job per background shell command.
# --------------------------------------------------------------------------
class Job:
    """A single background shell command.

    Thread-safety: all mutable state (``status``, buffers, totals, waiters) is
    guarded by ``self.lock``. The subprocess is drained by dedicated daemon
    threads so a child writing lots of output can never deadlock on a full pipe,
    and so that nothing blocks the asyncio event loop.

    Status only becomes terminal inside :meth:`_maybe_finalize_locked`, which
    runs once the process has been reaped *and* both output pipes have been
    drained. This keeps ``running`` truthful and prevents half-collected
    snapshots from looking "completed".
    """

    _READ_CHUNK = 65536
    _SELECT_TIMEOUT = 0.2

    def __init__(
        self,
        job_id: str,
        command: str,
        max_runtime: float,
        max_output_chars: int,
        drain_grace: float,
        exec_order: int = -1,
    ) -> None:
        self.job_id = job_id
        self.command = command
        self.max_runtime = max_runtime
        self.max_output_chars = max_output_chars
        self.drain_grace = max(0.0, drain_grace)
        self.exec_order = exec_order

        self.lock = threading.RLock()
        self.done = threading.Event()
        self._stop_reads = threading.Event()
        # A job is constructed "queued"; an immediate (parallel) job flips to
        # running inside start(), and an ordered job stays queued until the
        # sequencer releases it.
        self.status = STATUS_QUEUED
        self.exit_code: int | None = None
        self.error: str | None = None
        self.pid: int | None = None

        self.created_at: float = time.monotonic()
        self.created_wall: float = time.time()
        # Set when the subprocess actually launches, so queued time is excluded
        # from duration_seconds.
        self.started_at: float | None = None
        self.started_wall: float | None = None
        self.ended_at: float | None = None
        self._started = False

        # Output is decoded incrementally so truncation never splits a UTF-8
        # character; ``_kept`` counts characters, ``_total`` counts bytes read.
        self._stdout_parts: list[str] = []
        self._stderr_parts: list[str] = []
        self._stdout_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._stderr_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._stdout_total = 0
        self._stderr_total = 0
        self._stdout_kept = 0
        self._stderr_kept = 0

        self._readers_left = 0
        self._reaped = False
        self._terminate_requested = False
        self._timeout_requested = False
        self._waiters: list[tuple[asyncio.AbstractEventLoop, anyio.Event]] = []
        self._timer: threading.Timer | None = None
        self._drain_timer: threading.Timer | None = None

        self.process: subprocess.Popen | None = None
        self._threads: list[threading.Thread] = []

    # -- lifecycle -----------------------------------------------------------
    def start(self, cwd: str) -> None:
        """Launch the subprocess and its I/O/wait threads. Never raises.

        An ordered job is constructed ``queued`` and only reaches this method
        once the sequencer releases it. If it was terminated while queued (or
        already started), this is a no-op.
        """
        with self.lock:
            if self.done.is_set() or self._started:
                return
            self._started = True
            self.status = STATUS_RUNNING
            self.started_at = time.monotonic()
            self.started_wall = time.time()

        try:
            self.process = subprocess.Popen(
                self.command,
                shell=True,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except Exception as e:  # noqa: BLE001 - subprocess launch failure
            with self.lock:
                self.error = f"[server error] failed to start command: {e}"
                self.exit_code = None
                self._reaped = True
                self._readers_left = 0
                self._stop_reads.set()
                self._maybe_finalize_locked()
            return

        with self.lock:
            self.pid = self.process.pid
            self._readers_left = 2
            # Close the race where terminate()/shutdown() was called while the
            # process was still being spawned (pid/process were not yet set).
            killed_early = self._terminate_requested or self._timeout_requested

        if killed_early:
            self._kill()

        self._threads = [
            threading.Thread(target=self._pump, args=(self.process.stdout, True), daemon=True, name=f"jobs-{self.job_id[:8]}-out"),
            threading.Thread(target=self._pump, args=(self.process.stderr, False), daemon=True, name=f"jobs-{self.job_id[:8]}-err"),
            threading.Thread(target=self._reap, daemon=True, name=f"jobs-{self.job_id[:8]}-wait"),
        ]
        for t in self._threads:
            t.start()

        if self.max_runtime and self.max_runtime > 0:
            self._timer = threading.Timer(self.max_runtime, self._on_timeout)
            self._timer.daemon = True
            self._timer.start()

        if killed_early:
            # Ensure the timer cannot later re-kill or log a bogus timeout.
            with self.lock:
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None

        req_log.info(
            "JOB START   | id=%s | pid=%s | exec_order=%s | command=%s",
            self.job_id, self.pid, self.exec_order, _clip(self.command),
        )

    def _pump(self, stream, is_stdout: bool) -> None:
        """Drain one pipe. Keeps a bounded character prefix but reads to EOF.

        Uses ``select`` with a short timeout so the thread can also notice
        ``_stop_reads`` (set once the process is reaped and orphaned
        grandchildren would otherwise hold the pipe open forever).
        """
        try:
            fd = stream.fileno()
            while not self._stop_reads.is_set():
                try:
                    ready, _, _ = select.select([fd], [], [], self._SELECT_TIMEOUT)
                except (OSError, ValueError):
                    break
                if not ready:
                    continue
                try:
                    chunk = os.read(fd, self._READ_CHUNK)
                except (OSError, ValueError):
                    break
                if not chunk:
                    break
                self._store_output(chunk, is_stdout)
            # Flush any bytes the incremental decoder is holding (e.g. a
            # truncated trailing multibyte character).
            self._flush_decoder(is_stdout)
        except Exception as e:  # noqa: BLE001 - pipe read failure must not crash
            with self.lock:
                if self.error is None:
                    self.error = f"[server error] output read failed: {e}"
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
            with self.lock:
                self._readers_left -= 1
                self._maybe_finalize_locked()

    def _store_output(self, chunk: bytes, is_stdout: bool) -> None:
        decoder = self._stdout_decoder if is_stdout else self._stderr_decoder
        # Decode first, then account in *characters* so the byte size of a
        # multi-byte character never causes a false "truncated" report.
        text = decoder.decode(chunk)
        if not text:
            return
        with self.lock:
            if is_stdout:
                self._stdout_total += len(text)
                remaining = self.max_output_chars - self._stdout_kept
                if remaining > 0:
                    kept = text[:remaining]
                    self._stdout_parts.append(kept)
                    self._stdout_kept += len(kept)
            else:
                self._stderr_total += len(text)
                remaining = self.max_output_chars - self._stderr_kept
                if remaining > 0:
                    kept = text[:remaining]
                    self._stderr_parts.append(kept)
                    self._stderr_kept += len(kept)

    def _flush_decoder(self, is_stdout: bool) -> None:
        try:
            tail = self._stdout_decoder.decode(b"", final=True) if is_stdout else self._stderr_decoder.decode(b"", final=True)
        except Exception:  # noqa: BLE001
            tail = ""
        if not tail:
            return
        with self.lock:
            if is_stdout:
                self._stdout_total += len(tail)
                remaining = self.max_output_chars - self._stdout_kept
                if remaining > 0:
                    kept = tail[:remaining]
                    self._stdout_parts.append(kept)
                    self._stdout_kept += len(kept)
            else:
                self._stderr_total += len(tail)
                remaining = self.max_output_chars - self._stderr_kept
                if remaining > 0:
                    kept = tail[:remaining]
                    self._stderr_parts.append(kept)
                    self._stderr_kept += len(kept)

    def _reap(self) -> None:
        """Wait for the process to exit, capturing its exit code."""
        rc: int | None
        try:
            rc = self.process.wait()
        except Exception as e:  # noqa: BLE001
            rc = None
            with self.lock:
                self.error = f"[server error] wait failed: {e}"
        with self.lock:
            self.exit_code = rc
            self._reaped = True
            self._maybe_finalize_locked()
            needs_drain_guard = not self.done.is_set()
        if needs_drain_guard:
            # The top-level shell is gone but a pipe is still open (an orphaned
            # grandchild inherited it). Bound how long we wait for EOF.
            timer = threading.Timer(self.drain_grace, self._stop_reads.set)
            timer.daemon = True
            with self.lock:
                self._drain_timer = timer
            timer.start()

    def _maybe_finalize_locked(self) -> None:
        """Transition to a terminal status once the process and readers finish.

        ``done`` fires only after the process has been reaped *and* both output
        pipes have hit EOF, so the snapshot is complete when callers observe it.
        """
        if self.done.is_set():
            return
        if not self._reaped or self._readers_left > 0:
            return

        if self._timeout_requested:
            self.status = STATUS_TIMEOUT
            self.error = f"[process killed after {self.max_runtime:g}s max runtime]"
        elif self._terminate_requested:
            self.status = STATUS_TERMINATED
            self.error = "[process terminated by request]"
        elif self.exit_code is None or self.exit_code != 0:
            self.status = STATUS_FAILED
        else:
            self.status = STATUS_COMPLETED

        if self.ended_at is None:
            self.ended_at = time.monotonic()

        for timer_attr in ("_timer", "_drain_timer"):
            timer = getattr(self, timer_attr)
            if timer is not None:
                timer.cancel()
                setattr(self, timer_attr, None)

        waiters = self._waiters
        self._waiters = []
        self.done.set()
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                # Event loop already closed (server shutting down) — ignore.
                pass

    def _on_timeout(self) -> None:
        with self.lock:
            if self.done.is_set() or self._timeout_requested:
                return
            self._timeout_requested = True
        log.warning("JOB TIMEOUT | id=%s | pid=%s", self.job_id, self.pid)
        self._kill()

    def terminate(self) -> None:
        """Request termination of the process group (non-blocking, idempotent).

        The process is signalled immediately but the status stays ``running``
        until it is actually reaped, so callers never observe a "terminated"
        job that is still alive. A job that is still ``queued`` has no process
        yet, so it is finalized immediately and the sequencer will not launch
        it. Await ``done`` (or use ``terminate_job``) to observe the terminal
        state.
        """
        with self.lock:
            if self.done.is_set() or self._terminate_requested:
                return
            self._terminate_requested = True
            if not self._started:
                # Nothing to signal: finalize the queued job in place.
                self.error = "[process terminated by request]"
                self._reaped = True
                self._readers_left = 0
                self._stop_reads.set()
                log.warning("JOB TERMINATE | id=%s | pid=%s | (queued)", self.job_id, self.pid)
                self._maybe_finalize_locked()
                return
        log.warning("JOB TERMINATE | id=%s | pid=%s", self.job_id, self.pid)
        self._kill()

    def wait_done(self, timeout: float) -> bool:
        """Block (for non-async callers) until the job is terminal."""
        return self.done.wait(timeout=max(0.0, timeout))

    def _kill(self) -> None:
        """SIGKILL the whole process group.

        ``start_new_session=True`` makes the direct child a session/group leader,
        so its pid *is* the pgid. We always signal the group — even if the
        top-level shell has already exited — so surviving subshells/background
        children (which otherwise hold the output pipes open and leak threads)
        are reaped too.
        """
        proc = self.process
        pid = self.pid
        if pid is not None:
            try:
                os.killpg(pid, signal.SIGKILL)
                return
            except ProcessLookupError:
                # Group already gone; fall through to a direct kill attempt.
                pass
            except Exception:  # noqa: BLE001 - fall back to direct kill
                pass
        if proc is not None:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass

    # -- waiting -------------------------------------------------------------
    @property
    def running(self) -> bool:
        return not self.done.is_set()

    def add_waiter(self, loop: asyncio.AbstractEventLoop, event: anyio.Event) -> None:
        with self.lock:
            if self.done.is_set():
                try:
                    loop.call_soon_threadsafe(event.set)
                except RuntimeError:
                    pass
                return
            self._waiters.append((loop, event))

    def remove_waiter(self, event: anyio.Event) -> None:
        with self.lock:
            self._waiters = [(l, e) for (l, e) in self._waiters if e is not event]

    # -- inspection ----------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            stdout = "".join(self._stdout_parts)
            stderr = "".join(self._stderr_parts)
            stdout_truncated = self._stdout_total > self._stdout_kept
            stderr_truncated = self._stderr_total > self._stderr_kept
            now = time.monotonic()
            ended = self.ended_at if self.ended_at is not None else now
            # Queued jobs have no runtime yet; duration measures execution only.
            duration = round(ended - self.started_at, 3) if self.started_at is not None else 0.0
            launched = self.started_at if self.started_at is not None else now
            queued_seconds = round(max(0.0, launched - self.created_at), 3)
            status = self.status
            exit_code = self.exit_code
            error = self.error
            pid = self.pid
            started_wall = self.started_wall
            created_wall = self.created_wall
            exec_order = self.exec_order

        if stdout_truncated:
            stdout += "\n...[stdout truncated]"
        if stderr_truncated:
            stderr += "\n...[stderr truncated]"
        if error:
            stderr = (stderr + "\n" + error) if stderr else error

        return {
            "job_id": self.job_id,
            "command": self.command,
            "status": status,
            "running": status == STATUS_RUNNING,
            "queued": status == STATUS_QUEUED,
            "completed": status in _TERMINAL_STATUSES,
            "success": status == STATUS_COMPLETED,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": stdout_truncated or stderr_truncated,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "duration_seconds": duration,
            "queued_seconds": queued_seconds,
            "exec_order": exec_order,
            "pid": pid,
            "started_at": started_wall,
            "enqueued_at": created_wall,
            "timed_out": status == STATUS_TIMEOUT,
        }

    def summary(self) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            ended = self.ended_at if self.ended_at is not None else now
            duration = round(ended - self.started_at, 3) if self.started_at is not None else 0.0
            return {
                "job_id": self.job_id,
                "command": self.command,
                "status": self.status,
                "running": self.status == STATUS_RUNNING,
                "queued": self.status == STATUS_QUEUED,
                "exit_code": self.exit_code,
                "exec_order": self.exec_order,
                "pid": self.pid,
                "duration_seconds": duration,
            }

    def ended_age(self) -> float:
        with self.lock:
            if self.ended_at is None:
                return 0.0
            return time.monotonic() - self.ended_at


@dataclass
class _SequencedJob:
    """One queued entry in the process-wide execution-order chain."""

    order: int
    job: Job
    start: Callable[[], None]
    arrived_at: float = field(default_factory=time.monotonic)
    released: bool = False


class JobSequencer:
    """Process-wide chain that enforces ``exec_order`` across tool calls.

    Semantics (see the module docstring): ``order <= 0`` jobs are never
    submitted here. A positive job is released once every *registered* lower
    order has finished. A lower order that has not registered at all is waited
    for at most ``register_timeout`` seconds, so an out-of-order arrival (2
    before 1) still orders correctly but a missing/mistyped predecessor cannot
    hang the call forever. Equal orders do not gate each other, so duplicates
    run in parallel. The chain resets once every job in it is terminal, which
    lets a later turn start a fresh batch at order 1.
    """

    def __init__(self, register_timeout: float = DEFAULT_SEQUENCE_REGISTER_TIMEOUT) -> None:
        self._lock = threading.RLock()
        self._entries: list[_SequencedJob] = []
        self._register_timeout = max(0.0, register_timeout)
        self._wake_timer: threading.Timer | None = None
        self._closed = False

    # -- public --------------------------------------------------------------
    def submit(self, order: int, job: Job, start: Callable[[], None]) -> None:
        """Register an ordered job and try to advance the chain."""
        with self._lock:
            if self._closed:
                # Server is shutting down; never start new work.
                job.terminate()
                return
            self._entries.append(_SequencedJob(order=order, job=job, start=start))
            self._pump_locked()

    def close(self) -> None:
        """Drop all state and cancel any pending wake timer (shutdown)."""
        with self._lock:
            self._closed = True
            self._entries.clear()
            if self._wake_timer is not None:
                self._wake_timer.cancel()
                self._wake_timer = None

    # -- internals -----------------------------------------------------------
    def _pump_locked(self) -> None:
        if self._closed:
            return
        for entry in list(self._entries):
            if entry.released or entry.job.done.is_set():
                continue
            if self._can_start_locked(entry):
                entry.released = True
                self._launch(entry)
        self._maybe_reset_locked()
        self._schedule_wake_locked()

    def _can_start_locked(self, entry: _SequencedJob) -> bool:
        lower = [e for e in self._entries if e is not entry and e.order < entry.order]
        if any(not e.job.done.is_set() for e in lower):
            return False
        # ``lower`` holds distinct orders in [1, order). They cover every slot
        # below ``order`` iff there are exactly order-1 of them.
        if len({e.order for e in lower}) < entry.order - 1:
            return (time.monotonic() - entry.arrived_at) >= self._register_timeout
        return True

    def _registration_deadline_locked(self, entry: _SequencedJob) -> float | None:
        """Return when a missing-predecessor wait expires, or None if not waiting."""
        lower = [e for e in self._entries if e is not entry and e.order < entry.order]
        if any(not e.job.done.is_set() for e in lower):
            return None  # blocked on a live job; its completion will wake us
        if len({e.order for e in lower}) >= entry.order - 1:
            return None  # no gap
        return entry.arrived_at + self._register_timeout

    def _launch(self, entry: _SequencedJob) -> None:
        try:
            entry.start()
        except Exception as e:  # noqa: BLE001 - launch failure must not kill the chain
            log.exception("Failed to launch sequenced job %s: %s", entry.job.job_id, e)
        # Completion of this job (or an immediate launch failure) advances the
        # chain. Job.start never raises, so the watcher always has a job to wait on.
        threading.Thread(
            target=self._watch,
            args=(entry.job,),
            daemon=True,
            name=f"seq-{entry.job.job_id[:8]}",
        ).start()

    def _watch(self, job: Job) -> None:
        job.done.wait()
        self._wake()

    def _wake(self) -> None:
        with self._lock:
            self._wake_timer = None
            if self._closed:
                return
            self._pump_locked()

    def _maybe_reset_locked(self) -> None:
        if not self._entries:
            return
        if all(e.job.done.is_set() for e in self._entries):
            self._entries.clear()
            if self._wake_timer is not None:
                self._wake_timer.cancel()
                self._wake_timer = None

    def _schedule_wake_locked(self) -> None:
        if self._wake_timer is not None:
            self._wake_timer.cancel()
            self._wake_timer = None
        if self._closed:
            return
        deadlines = [
            d for e in self._entries
            if not e.released and not e.job.done.is_set()
            for d in (self._registration_deadline_locked(e),)
            if d is not None
        ]
        if not deadlines:
            return
        delay = max(0.0, min(deadlines) - time.monotonic())
        timer = threading.Timer(delay if delay > 0 else 0.0001, self._wake)
        timer.daemon = True
        self._wake_timer = timer
        timer.start()


class JobManager:
    """Registry of active and completed jobs, shared across MCP sessions."""

    def __init__(self, sequence_register_timeout: float = DEFAULT_SEQUENCE_REGISTER_TIMEOUT) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.RLock()
        self._sequencer = JobSequencer(sequence_register_timeout)

    # -- creation ------------------------------------------------------------
    def start(
        self,
        cfg: Config,
        command: str,
        max_runtime: float,
        exec_order: int = -1,
    ) -> Job:
        job_id = uuid.uuid4().hex
        job = Job(
            job_id,
            command,
            max_runtime,
            cfg.max_output_chars,
            cfg.orphan_drain_grace,
            exec_order=exec_order,
        )
        if exec_order > 0:
            # Publish first so a queued job is discoverable (get_job /
            # terminate_job) and cannot be lost while it waits its turn.
            with self._lock:
                self._reap_locked(cfg)
                self._jobs[job_id] = job
                self._order.append(job_id)
                self._enforce_capacity_locked(cfg)
            self._sequencer.submit(exec_order, job, lambda: job.start(cfg.cwd))
            return job

        # Parallel (historical) path: launch first, then publish so a job is
        # never visible before it has a pid.
        try:
            job.start(cfg.cwd)
        except Exception as e:  # noqa: BLE001 - defensive; Job.start already guards
            log.exception("Unexpected error starting job %s: %s", job_id, e)
        with self._lock:
            self._reap_locked(cfg)
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._enforce_capacity_locked(cfg)
        return job

    # -- lookup --------------------------------------------------------------
    def get(self, cfg: Config, job_id: str) -> Job | None:
        with self._lock:
            self._reap_locked(cfg)
            return self._jobs.get(job_id)

    def list(self, cfg: Config) -> list[Job]:
        with self._lock:
            self._reap_locked(cfg)
            return [self._jobs[jid] for jid in self._order if jid in self._jobs]

    # -- cleanup -------------------------------------------------------------
    def _reap_locked(self, cfg: Config) -> int:
        """Drop completed jobs older than the retention window."""
        retention = cfg.job_retention_seconds
        if retention is None or retention < 0:
            return 0
        removed = 0
        for jid in list(self._jobs.keys()):
            job = self._jobs[jid]
            if job.done.is_set() and job.ended_age() > retention:
                del self._jobs[jid]
                removed += 1
        if removed:
            self._order = [jid for jid in self._order if jid in self._jobs]
        return removed

    def _enforce_capacity_locked(self, cfg: Config) -> None:
        """Bound the retained *completed* job history.

        Only finished jobs (``done`` set) are eligible for eviction; a running
        job is never dropped, because that would make its process unreachable.
        """
        max_jobs = cfg.max_jobs
        if not max_jobs or max_jobs <= 0:
            return
        self._order = [jid for jid in self._order if jid in self._jobs]
        terminal = [jid for jid in self._order if self._jobs[jid].done.is_set()]
        excess = len(terminal) - max_jobs
        if excess <= 0:
            return
        for jid in terminal[:excess]:
            self._jobs.pop(jid, None)
        self._order = [jid for jid in self._order if jid in self._jobs]

    def cleanup(self, cfg: Config, older_than_seconds: float | None = None) -> int:
        """Force cleanup. Returns number of jobs removed."""
        with self._lock:
            if older_than_seconds is None:
                return self._reap_locked(cfg)
            age = _positive_float(older_than_seconds, 0.0)
            removed = 0
            for jid in list(self._jobs.keys()):
                job = self._jobs[jid]
                if job.done.is_set() and job.ended_age() > age:
                    del self._jobs[jid]
                    removed += 1
            if removed:
                self._order = [jid for jid in self._order if jid in self._jobs]
            return removed

    def shutdown(self, wait_seconds: float = 3.0) -> None:
        """Terminate every running/queued job and give it a bounded time to die."""
        with self._lock:
            jobs = [j for j in self._jobs.values() if j.running]
        for job in jobs:
            job.terminate()
        deadline = time.monotonic() + max(0.0, wait_seconds)
        for job in jobs:
            job.wait_done(max(0.0, deadline - time.monotonic()))
        self._sequencer.close()
        log.info("JobManager shutdown: terminated %d running job(s)", len(jobs))


# --------------------------------------------------------------------------
# Async waiting helpers
# --------------------------------------------------------------------------
def _resolve_wait_seconds(cfg: Config, requested: float | None) -> float:
    """Clamp a caller-supplied wait to [0, MAX_SYNC_WAIT_SECONDS]; reject NaN."""
    if requested is None:
        value = cfg.wait_seconds
    else:
        try:
            value = float(requested)
        except (TypeError, ValueError):
            value = cfg.wait_seconds
    if math.isnan(value) or math.isinf(value) or value < 0:
        value = 0.0
    return min(value, MAX_SYNC_WAIT_SECONDS)


def _resolve_max_runtime(cfg: Config, timeout_seconds: float | None) -> float:
    if timeout_seconds is None:
        value = cfg.max_runtime_seconds
    else:
        value = _positive_float(timeout_seconds, 0.0)
    return value if value and value > 0 else 0.0


MAX_EXEC_ORDER = 100_000


def _resolve_exec_order(value: Any) -> int:
    """Normalize ``exec_order``: a value ``<= 0`` means parallel; ``> 0`` is a slot.

    ``-1`` (the default) means "run immediately, no ordering". Positive integers
    identify a slot in the process-wide sequence: 1 runs first, 2 waits for 1,
    and so on. Non-integral, non-numeric or boolean values are rejected.
    """
    if value is None:
        return -1
    if isinstance(value, bool):
        raise ValueError("exec_order must be an integer (use -1 for parallel), not a boolean")
    if isinstance(value, int):
        order = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"exec_order must be an integer, got {value!r}")
        order = int(value)
    elif isinstance(value, str):
        try:
            order = int(value.strip())
        except ValueError:
            raise ValueError(f"exec_order must be an integer, got {value!r}") from None
    else:
        raise ValueError(f"exec_order must be an integer, got {type(value).__name__}")
    if order > MAX_EXEC_ORDER:
        raise ValueError(f"exec_order must be <= {MAX_EXEC_ORDER}, got {order}")
    return order


async def _await_job(job: Job, wait_seconds: float) -> bool:
    """Wait (without blocking the event loop) up to ``wait_seconds``.

    Returns True if the job reached a terminal state, False on timeout.
    """
    if job.done.is_set() or wait_seconds <= 0:
        return job.done.is_set()

    try:
        loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:  # pragma: no cover - non-asyncio backend / no loop
        loop = None

    if loop is not None:
        event = anyio.Event()
        job.add_waiter(loop, event)
        try:
            with anyio.move_on_after(wait_seconds):
                await event.wait()
        finally:
            job.remove_waiter(event)
        return job.done.is_set()

    # Fallback for non-asyncio event loops: cooperative polling.
    with anyio.move_on_after(wait_seconds):  # pragma: no cover
        while not job.done.is_set():
            await anyio.sleep(_POLL_INTERVAL_SECONDS)
    return job.done.is_set()


# --------------------------------------------------------------------------
# Shell service — owns configuration, the job registry and the tool methods.
# --------------------------------------------------------------------------
@dataclass
class _UploadSession:
    """State of one chunked upload. Bytes go to a temp file in the target directory."""

    target: str
    tmp: str
    overwrite: bool
    executable: bool
    received: int = 0
    sha: Any = field(default_factory=hashlib.sha256)
    last_active: float = field(default_factory=time.monotonic)
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def _decode_chunk(content_base64: str) -> bytes:
    try:
        return base64.b64decode(content_base64, validate=True)
    except (ValueError, TypeError) as e:
        raise ValueError(f"content_base64 is not valid base64: {e}") from e


# --------------------------------------------------------------------------
# Screenshot backends
# --------------------------------------------------------------------------
# Screenshots are taken by shelling out to whichever CLI capture tool is already
# installed on the host; there are no Python image dependencies. Backends are
# tried in priority order (or just the forced one) until one produces a file.
# Every command is passed as an argv list — never through a shell.
SCREENSHOT_DEFAULT_TIMEOUT = 20.0

# Output extension -> (format, mime type). Any other extension is treated as
# "unknown" with an opaque mime type rather than guessing.
_SCREENSHOT_FORMATS: dict[str, tuple[str, str]] = {
    ".png": ("png", "image/png"),
    ".jpg": ("jpeg", "image/jpeg"),
    ".jpeg": ("jpeg", "image/jpeg"),
    ".webp": ("webp", "image/webp"),
    ".gif": ("gif", "image/gif"),
    ".bmp": ("bmp", "image/bmp"),
    ".tif": ("tiff", "image/tiff"),
    ".tiff": ("tiff", "image/tiff"),
    ".ppm": ("ppm", "image/x-portable-pixmap"),
    ".pnm": ("pnm", "image/x-portable-anymap"),
}

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    """Return ``(width, height)`` from a PNG IHDR header, or None.

    Standard library only: the PNG signature is followed by the IHDR chunk whose
    first 8 payload bytes are width and height as big-endian uint32.
    """
    if len(data) >= 24 and data[:8] == _PNG_SIGNATURE and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        return int(width), int(height)
    return None


def _screenshot_format(target: str) -> tuple[str, str]:
    """Map a target path's extension to ``(format, mime_type)``."""
    ext = os.path.splitext(target)[1].lower()
    return _SCREENSHOT_FORMATS.get(ext, (ext.lstrip(".") or "unknown", "application/octet-stream"))


def _resolve_screenshot_timeout(value: Any, default: float = SCREENSHOT_DEFAULT_TIMEOUT) -> float:
    """Coerce a per-backend timeout to a finite, positive float or ``default``."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f) or f <= 0:
        return default
    return f


@dataclass(frozen=True)
class _ScreenshotBackend:
    """One CLI capture backend.

    ``build_argv`` maps ``(target, region)`` to an argv list; the special
    ``xwd+ffmpeg`` backend has no single argv (it is a two-step pipeline) and
    leaves it as ``None``. ``extra_binaries`` are additional executables the
    backend needs besides ``binary``.
    """

    name: str
    binary: str
    supports_region: bool
    build_argv: Callable[[str, list[int] | None], list[str]] | None
    extra_binaries: tuple[str, ...] = ()


def _argv_scrot(target: str, region: list[int] | None) -> list[str]:
    if region is None:
        return ["scrot", "-o", target]
    x, y, w, h = region
    return ["scrot", "-a", f"{x},{y},{w},{h}", "-o", target]


def _argv_maim(target: str, region: list[int] | None) -> list[str]:
    if region is None:
        return ["maim", target]
    x, y, w, h = region
    return ["maim", "-g", f"{w}x{h}+{x}+{y}", target]


def _argv_grim(target: str, region: list[int] | None) -> list[str]:
    if region is None:
        return ["grim", target]
    x, y, w, h = region
    return ["grim", "-g", f"{x},{y} {w}x{h}", target]


def _argv_gnome_screenshot(target: str, region: list[int] | None) -> list[str]:
    # gnome-screenshot cannot crop, so this backend is skipped for regions.
    return ["gnome-screenshot", "-f", target]


def _argv_import(target: str, region: list[int] | None) -> list[str]:
    if region is None:
        return ["import", "-window", "root", target]
    x, y, w, h = region
    return ["import", "-window", "root", "-crop", f"{w}x{h}+{x}+{y}", "+repage", target]


# Priority order: dedicated X11/Wayland capture tools first, then ImageMagick,
# then the always-available-on-X11 xwd -> ffmpeg pipeline.
_SCREENSHOT_BACKENDS: tuple[_ScreenshotBackend, ...] = (
    _ScreenshotBackend("scrot", "scrot", True, _argv_scrot),
    _ScreenshotBackend("maim", "maim", True, _argv_maim),
    _ScreenshotBackend("grim", "grim", True, _argv_grim),
    _ScreenshotBackend("gnome-screenshot", "gnome-screenshot", False, _argv_gnome_screenshot),
    _ScreenshotBackend("import", "import", True, _argv_import),
    _ScreenshotBackend("xwd+ffmpeg", "xwd", True, None, ("ffmpeg",)),
)

_SCREENSHOT_BACKENDS_BY_NAME: dict[str, _ScreenshotBackend] = {b.name: b for b in _SCREENSHOT_BACKENDS}


class ShellService:
    """Binds one :class:`Config` and :class:`JobManager` to the MCP tool methods.

    Tool methods read ``self.cfg``/``self.manager`` instead of module globals, so
    multiple independently-configured servers can coexist (tests, embedders).
    A lightweight daemon thread periodically reaps expired completed jobs even
    when no requests are arriving.
    """

    def __init__(self, cfg: Config, manager: JobManager | None = None) -> None:
        self.cfg = cfg
        self.manager = (
            manager
            if manager is not None
            else JobManager(sequence_register_timeout=cfg.sequence_register_timeout)
        )
        self._start_time = time.monotonic()
        self._stop_cleanup = threading.Event()
        self._reaper: threading.Thread | None = None
        self._reaper_started = False
        self._uploads: dict[str, _UploadSession] = {}
        self._uploads_lock = threading.Lock()

    def start_reaper(self) -> None:
        """Start the periodic cleanup thread (idempotent).

        Not started at construction time so merely importing the module or
        building a throwaway service never spawns background threads.
        """
        interval = self.cfg.cleanup_interval_seconds
        if self._reaper_started or not interval or interval <= 0:
            return
        self._reaper_started = True
        self._reaper = threading.Thread(target=self._cleanup_loop, args=(interval,), daemon=True, name="jobs-reaper")
        self._reaper.start()

    def _cleanup_loop(self, interval: float) -> None:
        while not self._stop_cleanup.wait(interval):
            try:
                removed = self.manager.cleanup(self.cfg)
                self.sweep_uploads()
                if removed:
                    req_log.info("CLEANUP     | reaped %d expired job(s)", removed)
            except Exception:  # noqa: BLE001 - reaper must never die
                log.exception("Job cleanup reaper error")

    # -- tools ---------------------------------------------------------------
    async def run_shell_command(
        self,
        command: str,
        timeout_seconds: float | None = None,
        wait_seconds: float | None = None,
        exec_order: int = -1,
    ) -> dict[str, Any]:
        self.validate_command(command)
        order = _resolve_exec_order(exec_order)
        wait = _resolve_wait_seconds(self.cfg, wait_seconds)
        max_runtime = _resolve_max_runtime(self.cfg, timeout_seconds)

        req_log.info(
            "EXEC REQUEST | cwd=%s | wait=%ss | max_runtime=%ss | exec_order=%s | command=%s",
            self.cfg.cwd, wait, max_runtime or "unlimited", order, _clip(command),
        )

        job = self.manager.start(self.cfg, command, max_runtime, exec_order=order)
        finished = await _await_job(job, wait)
        result = job.snapshot()
        if not finished:
            result["note"] = self._wait_note(job)

        req_log.info(
            "EXEC RESULT  | id=%s | status=%s | exit_code=%s | exec_order=%s | duration=%ss | stdout_len=%d | stderr_len=%d",
            job.job_id, result["status"], result["exit_code"], result["exec_order"],
            result["duration_seconds"], len(result["stdout"]), len(result["stderr"]),
        )
        return result

    async def get_job(self, job_id: str, wait_seconds: float = 0.0) -> dict[str, Any]:
        job = self.manager.get(self.cfg, job_id)
        if job is None:
            req_log.info("JOB QUERY   | id=%s | found=False", job_id)
            return {"found": False, "error": f"unknown job_id: {job_id}", "job_id": job_id}

        wait = _resolve_wait_seconds(self.cfg, wait_seconds)
        if job.running and wait > 0:
            await _await_job(job, wait)
        result = job.snapshot()
        result["found"] = True
        req_log.info("JOB QUERY   | id=%s | found=True | status=%s", job_id, result["status"])
        return result

    async def list_jobs(self) -> dict[str, Any]:
        jobs = self.manager.list(self.cfg)
        summaries = [j.summary() for j in jobs]
        running_count = sum(1 for s in summaries if s["running"])
        req_log.info("JOB LIST    | count=%d | running=%d", len(summaries), running_count)
        return {
            "jobs": summaries,
            "count": len(summaries),
            "running": running_count,
        }

    async def terminate_job(self, job_id: str, grace_seconds: float = 2.0) -> dict[str, Any]:
        job = self.manager.get(self.cfg, job_id)
        if job is None:
            req_log.info("JOB TERM    | id=%s | found=False", job_id)
            return {"found": False, "error": f"unknown job_id: {job_id}", "job_id": job_id}
        if not job.done.is_set():
            job.terminate()
            grace = _positive_float(grace_seconds, 2.0)
            if grace > 0:
                await _await_job(job, grace)
        result = job.snapshot()
        result["found"] = True
        req_log.info("JOB TERM    | id=%s | found=True | status=%s", job_id, result["status"])
        return result

    async def cleanup_jobs(self, older_than_seconds: float | None = None) -> dict[str, Any]:
        removed = self.manager.cleanup(self.cfg, older_than_seconds)
        remaining = len(self.manager.list(self.cfg))
        return {"removed": removed, "count": remaining}

    async def get_diagnostics(self) -> dict[str, Any]:
        result = await asyncio.to_thread(self._get_diagnostics)
        req_log.info(
            "DIAGNOSTICS | uptime=%ss | active_jobs=%d | retained_jobs=%d | uploads=%d | rss_mb=%s",
            result["uptime_seconds"], result["active_jobs"], result["retained_jobs"],
            result["active_uploads"], result["max_rss_mb"] or "unknown",
        )
        return result

    def _get_diagnostics(self) -> dict[str, Any]:
        jobs = self.manager.list(self.cfg)
        running_jobs = sum(1 for j in jobs if j.running)
        with self._uploads_lock:
            active_uploads = len(self._uploads)

        max_rss_mb: float | None = None
        try:
            import resource
            max_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        except Exception:
            pass

        try:
            upload_dir = self._resolve_path(self.cfg.upload_dir)
        except ValueError:
            upload_dir = self.cfg.cwd

        return {
            "status": "ok",
            "uptime_seconds": round(time.monotonic() - self._start_time, 1),
            "pid": os.getpid(),
            "stateless_http": self.cfg.stateless_http,
            "json_response": self.cfg.json_response,
            "active_jobs": running_jobs,
            "retained_jobs": len(jobs),
            "active_uploads": active_uploads,
            "max_rss_mb": max_rss_mb,
            "cwd": self.cfg.cwd,
            "upload_dir": upload_dir,
            "auth_required": not self.cfg.no_auth,
        }

    def shutdown(self) -> None:
        self._stop_cleanup.set()
        self.manager.shutdown()

    # -- file transfer -------------------------------------------------------
    def _resolve_path(self, path: str) -> str:
        """Resolve a user-supplied path against the server's working directory."""
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be a non-empty string")
        return os.path.abspath(os.path.join(self.cfg.cwd, os.path.expanduser(path)))

    def resolve_upload_target(self, directory: Any, filename: Any) -> tuple[str, str]:
        """Resolve the destination folder and file path for a browser upload.

        ``directory`` may be absolute or relative to the server's working
        directory; a blank value falls back to ``cfg.upload_dir``. ``filename``
        must be a plain file name (no directory components).
        """
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("filename must be a non-empty string")
        name = filename.strip()
        if name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
            raise ValueError("filename must be a plain file name with no directory components")
        if not isinstance(directory, str) or not directory.strip():
            directory = self.cfg.upload_dir
        folder = self._resolve_path(directory.strip())
        return folder, os.path.join(folder, name)

    def inspect_upload_target(self, directory: Any, filename: Any) -> dict[str, Any]:
        """Describe where an upload would land, without writing anything."""
        folder, target = self.resolve_upload_target(directory, filename)
        parent_exists = os.path.isdir(folder)
        try:
            default_directory = self._resolve_path(self.cfg.upload_dir)
        except ValueError:
            default_directory = self.cfg.cwd
        return {
            "directory": folder,
            "filename": os.path.basename(target),
            "path": target,
            "parent_exists": parent_exists,
            "parent_is_file": os.path.exists(folder) and not parent_exists,
            "target_exists": os.path.exists(target) and not os.path.isdir(target),
            "target_is_dir": os.path.isdir(target),
            "default_directory": default_directory,
        }

    # Single-call upload: the whole file in one message. Fine for small files; use the
    # chunked tools (begin_upload / upload_chunk / finish_upload) for anything large.
    async def upload_file(
        self,
        path: str,
        content_base64: str,
        overwrite: bool = False,
        executable: bool = False,
    ) -> dict[str, Any]:
        target = self._resolve_path(path)
        return await asyncio.to_thread(self._write_file, target, content_base64, overwrite, executable)

    @staticmethod
    def _write_file(target: str, content_base64: str, overwrite: bool, executable: bool) -> dict[str, Any]:
        data = _decode_chunk(content_base64)
        if os.path.isdir(target):
            raise IsADirectoryError(f"{target} is a directory")
        existed = os.path.exists(target)
        if existed and not overwrite:
            raise FileExistsError(f"{target} already exists; pass overwrite=true to replace it")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f"{target}.part-{uuid.uuid4().hex[:8]}"
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if executable:
                os.chmod(tmp, 0o755)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        req_log.info("UPLOAD      | path=%s | bytes=%d | overwritten=%s", target, len(data), existed)
        return {
            "path": target,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "overwritten": existed,
        }


    # Single-call text/binary write: write a file from a plain text string.
    async def write_file(
        self,
        path: str,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        target = self._resolve_path(path)
        return await asyncio.to_thread(self._write_file_text, target, content, overwrite)

    @staticmethod
    def _write_file_text(target: str, content: str, overwrite: bool) -> dict[str, Any]:
        if os.path.isdir(target):
            raise IsADirectoryError(f"{target} is a directory")
        existed = os.path.isfile(target)
        if existed and not overwrite:
            raise FileExistsError(f"{target} already exists; pass overwrite=true to replace it")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        encoded = content.encode("utf-8")
        tmp = f"{target}.part-write"
        try:
            with open(tmp, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        req_log.info("WRITE_FILE  | path=%s | bytes=%d | overwritten=%s", target, len(encoded), existed)
        return {
            "path": target,
            "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "overwritten": existed,
        }

    # Single-call find-and-replace edit of an existing UTF-8 text file. The write
    # is atomic (temp file + fsync + os.replace), so an interrupted or failed edit
    # never leaves a half-written file behind.
    async def edit_file(
        self,
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
        expected_sha256: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        target = self._resolve_path(path)
        return await asyncio.to_thread(
            self._edit_file_text,
            target,
            old_string,
            new_string,
            replace_all,
            expected_sha256,
            dry_run,
        )

    @staticmethod
    def _edit_file_text(
        target: str,
        old_string: str,
        new_string: str,
        replace_all: bool,
        expected_sha256: str | None,
        dry_run: bool,
    ) -> dict[str, Any]:
        if not isinstance(old_string, str) or not isinstance(new_string, str):
            raise ValueError("old_string and new_string must be strings")
        if old_string == "":
            raise ValueError("old_string must be a non-empty string")
        if old_string == new_string:
            raise ValueError("old_string and new_string are identical; nothing to do")
        if not os.path.isfile(target):
            raise FileNotFoundError(f"no such file: {target}")

        with open(target, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(
                f"{target} is not valid UTF-8 text; use upload_file/download_file for binary files"
            ) from e

        old_sha = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or expected_sha256.strip().lower() != old_sha:
                raise ValueError(
                    f"sha256 mismatch: file is {old_sha}, expected {expected_sha256!r}; "
                    "re-read the file and retry"
                )

        occurrences = text.count(old_string)
        if occurrences == 0:
            raise ValueError("old_string was not found in the file")
        if occurrences > 1 and not replace_all:
            raise ValueError(
                f"old_string occurs {occurrences} times; include more surrounding context to "
                "make it unique, or pass replace_all=true to replace every occurrence"
            )

        if replace_all:
            updated = text.replace(old_string, new_string)
            replacements = occurrences
        else:
            updated = text.replace(old_string, new_string, 1)
            replacements = 1

        if dry_run:
            diff = "".join(
                difflib.unified_diff(
                    text.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=target,
                    tofile=target,
                )
            )
            req_log.info("EDIT_FILE   | path=%s | dry-run | replacements=%d", target, replacements)
            return {
                "path": target,
                "dry_run": True,
                "replacements": replacements,
                "diff": diff,
                "sha256": old_sha,
            }

        encoded = updated.encode("utf-8")
        # An in-place edit must not silently change the file's permission bits.
        try:
            mode = os.stat(target).st_mode & 0o7777
        except OSError:
            mode = None
        tmp = f"{target}.part-edit"
        try:
            with open(tmp, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            if mode is not None:
                os.chmod(tmp, mode)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

        new_sha = hashlib.sha256(encoded).hexdigest()
        req_log.info(
            "EDIT_FILE   | path=%s | replacements=%d | bytes=%d", target, replacements, len(encoded)
        )
        return {
            "path": target,
            "dry_run": False,
            "replacements": replacements,
            "bytes": len(encoded),
            "old_sha256": old_sha,
            "sha256": new_sha,
        }


    # Single-call append of a UTF-8 text string to the END of a file. Unlike
    # write_file/edit_file this never rewrites the existing bytes: the new content
    # is written with O_APPEND and fsync'd, so appending to a large file is cheap
    # and a successful call is durable. The file is created when missing unless
    # create=false.
    async def append_file(
        self,
        path: str,
        content: str,
        create: bool = True,
    ) -> dict[str, Any]:
        target = self._resolve_path(path)
        return await asyncio.to_thread(self._append_file_text, target, content, create)

    @staticmethod
    def _append_file_text(target: str, content: str, create: bool) -> dict[str, Any]:
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if os.path.isdir(target):
            raise IsADirectoryError(f"{target} is a directory")
        existed = os.path.isfile(target)
        if not existed and not create:
            raise FileNotFoundError(f"no such file: {target}; pass create=true to create it")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        encoded = content.encode("utf-8")
        # O_APPEND keeps the write at the current end of file, so it neither
        # truncates nor depends on the file's prior size.
        with open(target, "ab") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        size = os.path.getsize(target)
        req_log.info(
            "APPEND_FILE | path=%s | appended=%d | size=%d | created=%s",
            target,
            len(encoded),
            size,
            not existed,
        )
        return {
            "path": target,
            "bytes_appended": len(encoded),
            "bytes": size,
            "created": not existed,
        }


    # Chunked upload: begin -> upload_chunk (repeat) -> finish. Any size.
    async def begin_upload(self, path: str, overwrite: bool = False, executable: bool = False) -> dict[str, Any]:
        target = self._resolve_path(path)
        return await asyncio.to_thread(self._begin_upload, target, overwrite, executable)

    def _begin_upload(self, target: str, overwrite: bool, executable: bool) -> dict[str, Any]:
        if os.path.isdir(target):
            raise IsADirectoryError(f"{target} is a directory")
        if os.path.exists(target) and not overwrite:
            raise FileExistsError(f"{target} already exists; pass overwrite=true to replace it")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        upload_id = uuid.uuid4().hex
        tmp = f"{target}.part-{upload_id[:8]}"
        open(tmp, "wb").close()
        with self._uploads_lock:
            self._uploads[upload_id] = _UploadSession(
                target=target, tmp=tmp, overwrite=overwrite, executable=executable
            )
        req_log.info("UPLOAD BEGIN| id=%s | path=%s", upload_id, target)
        return {"upload_id": upload_id, "path": target, "chunk_max_bytes": UPLOAD_CHUNK_MAX_BYTES}

    def _get_upload(self, upload_id: str) -> _UploadSession:
        with self._uploads_lock:
            session = self._uploads.get(upload_id)
        if session is None:
            raise ValueError(f"unknown upload_id: {upload_id} (already finished, aborted, or expired)")
        return session

    async def upload_chunk(self, upload_id: str, offset: int, content_base64: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._upload_chunk, upload_id, offset, content_base64)

    def _upload_chunk(self, upload_id: str, offset: int, content_base64: str) -> dict[str, Any]:
        session = self._get_upload(upload_id)
        data = _decode_chunk(content_base64)
        if len(data) > UPLOAD_CHUNK_MAX_BYTES:
            raise ValueError(f"chunk is {len(data)} bytes; the per-call maximum is {UPLOAD_CHUNK_MAX_BYTES}")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        with session.lock:
            if session.closed:
                raise ValueError(f"upload {upload_id} is already finished or aborted")
            if offset > session.received:
                raise ValueError(
                    f"gap in upload: expected offset {session.received}, got {offset}. "
                    "Send chunks in order (or resend from the expected offset)."
                )
            end = offset + len(data)
            # Bytes below `received` were already accepted. A retry must match them exactly.
            overlap_end = min(end, session.received)
            if overlap_end > offset:
                with open(session.tmp, "rb") as fh:
                    fh.seek(offset)
                    existing = fh.read(overlap_end - offset)
                if existing != data[: overlap_end - offset]:
                    raise ValueError(f"chunk at offset {offset} conflicts with data already received")
            if end > session.received:
                new = data[session.received - offset:]
                with open(session.tmp, "ab") as fh:
                    fh.write(new)
                session.sha.update(new)
                session.received = end
            session.last_active = time.monotonic()
            req_log.info("UPLOAD CHUNK| id=%s | offset=%d | bytes=%d", upload_id, offset, len(data))
            return {"upload_id": upload_id, "received_bytes": session.received}

    async def finish_upload(self, upload_id: str, expected_sha256: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self._finish_upload, upload_id, expected_sha256)

    def _finish_upload(self, upload_id: str, expected_sha256: str | None) -> dict[str, Any]:
        session = self._get_upload(upload_id)
        with session.lock:
            if session.closed:
                raise ValueError(f"upload {upload_id} is already finished or aborted")
            digest = session.sha.hexdigest()
            if expected_sha256 and expected_sha256.lower() != digest:
                raise ValueError(
                    f"sha256 mismatch: expected {expected_sha256}, received {digest}. "
                    "The upload is still open; resend or abort it."
                )
            existed = os.path.exists(session.target)
            if existed and not session.overwrite:
                raise FileExistsError(f"{session.target} already exists; the upload is still open and can be aborted")
            with open(session.tmp, "rb+") as fh:
                fh.flush()
                os.fsync(fh.fileno())
            if session.executable:
                os.chmod(session.tmp, 0o755)
            os.replace(session.tmp, session.target)
            session.closed = True
            size = session.received
        with self._uploads_lock:
            self._uploads.pop(upload_id, None)
        req_log.info("UPLOAD DONE | id=%s | path=%s | bytes=%d | overwritten=%s", upload_id, session.target, size, existed)
        return {
            "path": session.target,
            "bytes": size,
            "sha256": digest,
            "overwritten": existed,
        }

    async def abort_upload(self, upload_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._abort_upload, upload_id)

    def _abort_upload(self, upload_id: str) -> dict[str, Any]:
        with self._uploads_lock:
            session = self._uploads.pop(upload_id, None)
        if session is None:
            return {"upload_id": upload_id, "aborted": False, "note": "unknown or already finished"}
        with session.lock:
            session.closed = True
            if os.path.exists(session.tmp):
                os.remove(session.tmp)
        req_log.info("UPLOAD ABORT| id=%s | path=%s", upload_id, session.target)
        return {"upload_id": upload_id, "aborted": True}

    def sweep_uploads(self, max_idle: float = UPLOAD_IDLE_TIMEOUT_SECONDS) -> int:
        """Abort uploads that have gone idle, so abandoned temp files do not pile up."""
        now = time.monotonic()
        with self._uploads_lock:
            stale = [uid for uid, s in self._uploads.items() if now - s.last_active > max_idle]
        for uid in stale:
            self._abort_upload(uid)
        return len(stale)

    # Chunked download: read `length` bytes starting at `offset`. Loop until eof.
    async def download_file(self, path: str, offset: int = 0, length: int | None = None) -> dict[str, Any]:
        target = self._resolve_path(path)
        if length is None:
            length = DOWNLOAD_CHUNK_MAX_BYTES
        if not isinstance(length, int) or length <= 0:
            raise ValueError("length must be a positive integer")
        if length > DOWNLOAD_CHUNK_MAX_BYTES:
            raise ValueError(f"length {length} exceeds the per-call maximum of {DOWNLOAD_CHUNK_MAX_BYTES}; read in more calls")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        return await asyncio.to_thread(self._read_chunk, target, offset, length)

    @staticmethod
    def _read_chunk(target: str, offset: int, length: int) -> dict[str, Any]:
        if not os.path.isfile(target):
            raise FileNotFoundError(f"no such file: {target}")
        with open(target, "rb") as fh:
            total = os.fstat(fh.fileno()).st_size
            if offset > total:
                raise ValueError(f"offset {offset} is past the end of the file ({total} bytes)")
            fh.seek(offset)
            data = fh.read(length)
        is_eof = offset + len(data) >= total
        req_log.info("DOWNLOAD    | path=%s | offset=%d | bytes=%d | eof=%s", target, offset, len(data), is_eof)
        return {
            "path": target,
            "offset": offset,
            "bytes": len(data),
            "total_bytes": total,
            "eof": is_eof,
            "content_base64": base64.b64encode(data).decode("ascii"),
        }

    async def file_sha256(self, path: str) -> dict[str, Any]:
        target = self._resolve_path(path)
        return await asyncio.to_thread(self._file_sha256, target)

    @staticmethod
    def _file_sha256(target: str) -> dict[str, Any]:
        if not os.path.isfile(target):
            raise FileNotFoundError(f"no such file: {target}")
        h = hashlib.sha256()
        size = 0
        with open(target, "rb") as fh:
            while block := fh.read(1024 * 1024):
                h.update(block)
                size += len(block)
        return {"path": target, "bytes": size, "sha256": h.hexdigest()}

    # -- git -----------------------------------------------------------------
    async def git_push(
        self,
        repo_path: str,
        commit_message: str | None = None,
        add_paths: list[str] | None = None,
        branch: str | None = None,
        remote: str = "origin",
    ) -> dict[str, Any]:
        repo = self._resolve_path(repo_path)
        return await asyncio.to_thread(self._git_push, repo, commit_message, add_paths, branch, remote)

    @staticmethod
    def _run_git(repo: str, *args: str) -> tuple[int, str, str]:
        # GIT_TERMINAL_PROMPT=0 makes git fail instead of hanging on a credentials prompt.
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        try:
            proc = subprocess.run(
                ["git", "-C", repo, *args],
                capture_output=True,
                text=True,
                timeout=GIT_TIMEOUT_SECONDS,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"git {' '.join(args)} timed out after {GIT_TIMEOUT_SECONDS:g}s") from e
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    @classmethod
    def _git_push(
        cls,
        repo: str,
        commit_message: str | None,
        add_paths: list[str] | None,
        branch: str | None,
        remote: str,
    ) -> dict[str, Any]:
        rc, top, err = cls._run_git(repo, "rev-parse", "--show-toplevel")
        if rc != 0:
            raise ValueError(f"not a git repository: {repo} ({err})")
        repo = top

        if branch is None:
            # symbolic-ref works on an unborn branch (no commits yet), unlike rev-parse --abbrev-ref.
            rc, branch_out, _ = cls._run_git(repo, "symbolic-ref", "--quiet", "--short", "HEAD")
            if rc != 0 or not branch_out:
                raise ValueError("repository is in detached HEAD state; pass branch explicitly")
            branch = branch_out

        # Stage either the requested paths or everything (.gitignore still applies).
        if add_paths:
            rc, _, err = cls._run_git(repo, "add", "--", *add_paths)
        else:
            rc, _, err = cls._run_git(repo, "add", "-A")
        if rc != 0:
            raise RuntimeError(f"git add failed: {err}")

        # `git diff --cached --quiet` exits 1 when there are staged changes, 0 when there are none.
        rc, _, err = cls._run_git(repo, "diff", "--cached", "--quiet")
        if rc not in (0, 1):
            raise RuntimeError(f"git diff failed: {err}")
        has_changes = rc == 1

        if has_changes:
            message = commit_message or "Update from remote shell MCP"
            rc, _, err = cls._run_git(repo, "commit", "-m", message)
            if rc != 0:
                raise RuntimeError(f"git commit failed: {err}")

        rc, head, _ = cls._run_git(repo, "rev-parse", "HEAD")
        commit_sha = head if rc == 0 else None

        rc, out, err = cls._run_git(repo, "push", "-u", remote, f"HEAD:refs/heads/{branch}")
        if rc != 0:
            raise RuntimeError(f"git push failed: {err or out}")

        req_log.info("GIT PUSH    | repo=%s | branch=%s | committed=%s | commit=%s", repo, branch, has_changes, commit_sha)
        return {
            "repo": repo,
            "branch": branch,
            "remote": remote,
            "committed": has_changes,
            "commit": commit_sha,
            "pushed": True,
            "push_output": err or out,
        }

    # -- screenshot ----------------------------------------------------------
    async def screenshot(
        self,
        path: str | None = None,
        region: list[int] | None = None,
        backend: str | None = None,
        display: str | None = None,
        inline: bool = True,
        timeout_seconds: float = SCREENSHOT_DEFAULT_TIMEOUT,
    ) -> CallToolResult:
        """Capture a screenshot on the host and return it as MCP image content."""
        region = self._validate_region(region)

        if path is None:
            target = self._default_screenshot_path()
        else:
            target = self._resolve_path(path)
            # Extension selects the output format; default to PNG when absent.
            if not os.path.splitext(target)[1]:
                target += ".png"

        timeout = _resolve_screenshot_timeout(timeout_seconds)
        effective_display = display if display else os.environ.get("DISPLAY")

        start = time.monotonic()
        used_backend = await asyncio.to_thread(
            self._capture_screenshot, target, region, backend, display, timeout
        )
        duration = round(time.monotonic() - start, 3)

        with open(target, "rb") as fh:
            data = fh.read()
        fmt, mime = _screenshot_format(target)

        metadata: dict[str, Any] = {
            "path": target,
            "bytes": len(data),
            "format": fmt,
            "mime_type": mime,
            "backend": used_backend,
            "region": region,
            "inline": bool(inline),
            "display": effective_display,
            "duration_seconds": duration,
        }
        if fmt == "png":
            dims = _png_dimensions(data)
            if dims is not None:
                metadata["width"], metadata["height"] = dims

        content: list[TextContent | ImageContent] = [
            TextContent(type="text", text=json.dumps(metadata, indent=2))
        ]
        if inline and data:
            content.append(
                ImageContent(
                    type="image",
                    data=base64.b64encode(data).decode("ascii"),
                    mimeType=mime,
                )
            )

        req_log.info(
            "SCREENSHOT  | backend=%s | path=%s | bytes=%s | inline=%s",
            used_backend, target, len(data), bool(inline),
        )
        return CallToolResult(content=content, structuredContent=metadata, isError=False)

    def _default_screenshot_path(self) -> str:
        """Unique default destination under the server working directory."""
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        return os.path.join(self.cfg.cwd, f"screenshot-{stamp}-{secrets.token_hex(4)}.png")

    @staticmethod
    def _validate_region(region: list[int] | None) -> list[int] | None:
        """Validate an ``[x, y, width, height]`` region, or return None."""
        if region is None:
            return None
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            raise ValueError("region must be a list of exactly 4 integers: [x, y, width, height]")
        values: list[int] = []
        for name, value in zip(("x", "y", "width", "height"), region):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"region {name} must be an integer, got {value!r}")
            values.append(value)
        x, y, width, height = values
        if x < 0 or y < 0:
            raise ValueError(f"region x and y must be >= 0, got x={x}, y={y}")
        if width <= 0 or height <= 0:
            raise ValueError(f"region width and height must be > 0, got width={width}, height={height}")
        return values

    def _capture_screenshot(
        self,
        target: str,
        region: list[int] | None = None,
        backend: str | None = None,
        display: str | None = None,
        timeout_seconds: float = SCREENSHOT_DEFAULT_TIMEOUT,
    ) -> str:
        """Run the first working capture backend, writing to ``target``.

        Blocking; call via ``asyncio.to_thread``. Returns the name of the backend
        that succeeded. Raises ``ValueError`` for an unknown forced backend and
        ``RuntimeError`` when every candidate fails.
        """
        env = dict(os.environ)
        if display:
            env["DISPLAY"] = display

        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)

        if backend is not None:
            if not isinstance(backend, str) or backend not in _SCREENSHOT_BACKENDS_BY_NAME:
                raise ValueError(
                    f"unknown screenshot backend {backend!r}; "
                    f"available: {', '.join(_SCREENSHOT_BACKENDS_BY_NAME)}"
                )
            candidates: list[_ScreenshotBackend] = [_SCREENSHOT_BACKENDS_BY_NAME[backend]]
        else:
            candidates = list(_SCREENSHOT_BACKENDS)

        attempts: list[str] = []
        for spec in candidates:
            if region is not None and not spec.supports_region:
                attempts.append(f"{spec.name}: skipped (cannot capture a region)")
                continue
            missing = [b for b in (spec.binary, *spec.extra_binaries) if shutil.which(b) is None]
            if missing:
                attempts.append(f"{spec.name}: not available (missing {', '.join(missing)})")
                continue
            try:
                if spec.name == "xwd+ffmpeg":
                    self._capture_xwd_ffmpeg(target, region, env, timeout_seconds)
                else:
                    assert spec.build_argv is not None  # non-special backends always define argv
                    argv = spec.build_argv(target, region)
                    self._run_screenshot_command(argv, env, timeout_seconds)
                if not os.path.isfile(target) or os.path.getsize(target) <= 0:
                    raise RuntimeError("command reported success but produced no image file")
                return spec.name
            except Exception as e:  # noqa: BLE001 - try the next backend
                attempts.append(f"{spec.name}: {e}")
                log.warning("SCREENSHOT BACKEND FAILED | backend=%s | error=%s", spec.name, e)
                try:
                    if os.path.isfile(target):
                        os.remove(target)
                except OSError:
                    pass

        detail = "; ".join(attempts) if attempts else "no backends configured"
        if backend is not None:
            raise RuntimeError(f"screenshot backend {backend!r} failed: {detail}")
        raise RuntimeError(
            "no screenshot backend succeeded. Attempted: "
            + detail
            + ". Install one of scrot, maim, grim, gnome-screenshot or ImageMagick "
            "'import'; on X11 also ensure DISPLAY is set (the xwd+ffmpeg fallback "
            "additionally needs xwd and ffmpeg)."
        )

    @staticmethod
    def _run_screenshot_command(argv: list[str], env: dict[str, str], timeout_seconds: float) -> None:
        """Run one capture command with no shell; raise RuntimeError on failure."""
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"timed out after {timeout_seconds:g}s") from e
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"exited with code {proc.returncode}: {err[:300] or 'no error output'}")

    @classmethod
    def _capture_xwd_ffmpeg(
        cls,
        target: str,
        region: list[int] | None,
        env: dict[str, str],
        timeout_seconds: float,
    ) -> None:
        """X11 fallback: capture an XWD dump with ``xwd``, convert with ``ffmpeg``."""
        tmp_dir = tempfile.mkdtemp(prefix="mcp-screenshot-")
        tmp_xwd = os.path.join(tmp_dir, "shot.xwd")
        try:
            cls._run_screenshot_command(
                ["xwd", "-root", "-silent", "-out", tmp_xwd], env, timeout_seconds
            )
            if not os.path.isfile(tmp_xwd) or os.path.getsize(tmp_xwd) <= 0:
                raise RuntimeError("xwd produced no data (is DISPLAY correct?)")
            argv = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_xwd]
            if region is not None:
                x, y, w, h = region
                argv += ["-vf", f"crop={w}:{h}:{x}:{y}"]
            argv.append(target)
            cls._run_screenshot_command(argv, env, timeout_seconds)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def validate_command(command: str) -> str:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        return command

    @staticmethod
    def _running_note(job: Job) -> str:
        return (
            f"Command is still running (status={job.status!r}). "
            f"Poll with get_job(job_id={job.job_id!r}) and terminate with "
            f"terminate_job(job_id={job.job_id!r})."
        )

    @staticmethod
    def _wait_note(job: Job) -> str:
        if job.status == STATUS_QUEUED:
            return (
                f"Command is queued (exec_order={job.exec_order}) and has not started yet; "
                f"it runs after earlier exec_order jobs finish. Poll with "
                f"get_job(job_id={job.job_id!r}) and terminate with "
                f"terminate_job(job_id={job.job_id!r})."
            )
        return ShellService._running_note(job)


# Human-readable descriptions attached to the bound tool methods.
run_shell_command_doc = """
Execute a shell command on the host system as a background job and return its result.

The command is always launched asynchronously and can never block the server.
If it finishes within the wait window the response looks synchronous; otherwise
a ``job_id`` is returned so the caller can poll ``get_job`` / terminate it.

Use ``exec_order`` when you are issuing several calls that must not race each
other: order 1 runs first, order 2 only after order 1 finishes, order 3 after
orders 1 and 2, and so on. Equal orders run in parallel; leave it at -1 for
ordinary parallel execution.

Args:
    command: The full shell command to run (e.g. "ls -la /tmp").
    timeout_seconds: Optional hard execution limit; the process is killed when
        exceeded. Omit for no limit (long commands keep running in background).
    wait_seconds: Optional seconds to wait for completion before returning a
        background job handle. Capped at 60s.
    exec_order: Execution order for race-free batching. -1 (default) runs
        immediately in parallel; 1 runs first; N > 1 starts only after every
        registered order below N finishes. A queued order that has not started
        within wait_seconds is returned with status "queued" and a job_id.

Returns:
    A dict including: command, exit_code, stdout, stderr, truncated,
    duration_seconds, status, job_id, running, queued, completed, timed_out,
    exec_order.
"""

get_job_doc = """
Query a background job by id.

Args:
    job_id: The id returned by run_shell_command or list_jobs.
    wait_seconds: Optionally wait up to this many seconds for completion (capped at 60s).

Returns:
    The job snapshot (status, stdout, stderr, exit_code, running, ...), or
    {"error": ..., "found": False} if the id is unknown.
"""

list_jobs_doc = """
List known jobs (active and recently completed).

Returns:
    {"jobs": [ {job_id, command, status, running, exit_code, pid, duration_seconds}, ... ],
     "count": N, "running": N}
"""

terminate_job_doc = """
Terminate a running job's process group.

Args:
    job_id: The job to terminate.
    grace_seconds: How long to wait after SIGKILL before returning.

Returns:
    The job snapshot, or {"error": ..., "found": False} if unknown.
"""

cleanup_jobs_doc = """
Remove completed jobs from the registry.

Args:
    older_than_seconds: Only remove jobs that finished more than this long ago.
        Omit to use the configured retention window.

Returns:
    {"removed": N, "count": remaining_jobs}
"""

upload_file_doc = """
Upload a whole file in one call (base64-encoded). Good for small files.

For large files use begin_upload, then upload_chunk repeatedly, then finish_upload.

Args:
    path: Destination path. Relative paths resolve against the server's working directory.
    content_base64: The file's bytes, base64-encoded.
    overwrite: Replace the file if it already exists (default false).
    executable: Mark the file executable (mode 755).

Returns:
    {"path", "bytes", "sha256", "overwritten"}.
"""


write_file_doc = """
Write a file from a plain-text string in a single call. Good for new files and small rewrites.

Args:
    path: Destination path. Relative paths resolve against the server's working directory.
    content: The file contents as a UTF-8 string.
    overwrite: Replace the file if it already exists (default false).

Returns:
    {"path", "bytes", "sha256", "overwritten"}.
"""

edit_file_doc = """
Edit an existing UTF-8 text file by replacing an exact string with another, in a
single atomic write. Good for targeted edits without re-uploading the whole file.

Args:
    path: File to edit. Relative paths resolve against the server's working directory.
    old_string: Exact text to find. It must occur exactly once unless replace_all=true.
    new_string: Replacement text. May be empty to delete the matched text.
    replace_all: Replace every occurrence instead of requiring a unique match
        (default false).
    expected_sha256: Optional sha256 of the file's *current* contents. When given,
        the edit is refused unless it matches (a guard against editing a file that
        changed since it was read). Use file_sha256 to obtain it.
    dry_run: When true, compute the edit and return a unified diff without writing
        anything (default false).

Returns:
    {"path", "dry_run", "replacements", "bytes", "sha256", "old_sha256"}.
    A dry run instead returns {"path", "dry_run": true, "replacements", "diff", "sha256"}.
"""


append_file_doc = """
Append a plain-text string to the end of a file in a single call. Use this
instead of write_file when you want to add to an existing file (a log, a data
file) without re-uploading or rewriting its existing contents.

Args:
    path: Destination path. Relative paths resolve against the server's working directory.
    content: The text to append, as a UTF-8 string. May be empty.
    create: Create the file (and any missing parent directories) when it does not
        exist yet (default true). With create=false a missing file is an error.

Returns:
    {"path", "bytes_appended", "bytes", "created"} where bytes is the file's new
    total size and created reports whether the file was created by this call.
    Use file_sha256 if you need a digest of the resulting file.
"""


begin_upload_doc = """
Start a chunked upload. Returns an upload_id to use with upload_chunk and finish_upload.

Args:
    path: Destination path. Relative paths resolve against the server's working directory.
    overwrite: Allow replacing an existing file when the upload finishes (default false).
    executable: Mark the file executable when it finishes (mode 755).

Returns:
    {"upload_id", "path", "chunk_max_bytes"}.
"""

upload_chunk_doc = """
Send one chunk of an open upload.

Chunks must be sent in order. Resending a chunk you already sent is safe and is checked
against the data already received. Use a chunk size up to chunk_max_bytes from begin_upload.

Args:
    upload_id: From begin_upload.
    offset: Byte offset of this chunk in the file (0 for the first chunk).
    content_base64: The chunk's bytes, base64-encoded.

Returns:
    {"upload_id", "received_bytes"}.
"""

finish_upload_doc = """
Complete a chunked upload: verify, fsync, and move it into place.

Args:
    upload_id: From begin_upload.
    expected_sha256: Optional sha256 of the whole file. If given, the upload is rejected on mismatch.

Returns:
    {"path", "bytes", "sha256", "overwritten"}.
"""

abort_upload_doc = """
Cancel an open upload and delete its temp file. Uploads idle for 24 hours are also aborted.

Args:
    upload_id: From begin_upload.
"""

download_file_doc = """
Read part of a file, base64-encoded. Read a large file by looping: start at offset 0 and
advance offset by the returned bytes until eof is true.

Args:
    path: File to read. Relative paths resolve against the server's working directory.
    offset: Byte offset to start from (default 0).
    length: Bytes to read in this call (default and maximum: DOWNLOAD_CHUNK_MAX_BYTES).

Returns:
    {"path", "offset", "bytes", "total_bytes", "eof", "content_base64"}.
"""

file_sha256_doc = """
Compute the sha256 of a file on the server, streaming it, so it works for any size.

Args:
    path: File to hash. Relative paths resolve against the server's working directory.

Returns:
    {"path", "bytes", "sha256"}.
"""

git_push_doc = """
Commit and push a git repository on the server to its remote (for example GitHub).

Stages changes, commits them if anything is staged, then pushes the current branch. Uses the
server's existing git credentials. Never prompts for a password, so it fails instead of hanging.

Args:
    repo_path: Path to the repository (a subdirectory of it is fine).
    commit_message: Commit message. Default: "Update from remote shell MCP". Ignored if there are no changes.
    add_paths: Specific paths to stage. Omit to stage everything (.gitignore still applies).
    branch: Branch to push to. Default: the current branch.
    remote: Remote name. Default: origin.

Returns:
    {"repo", "branch", "remote", "committed", "commit", "pushed", "push_output"}.
"""


get_diagnostics_doc = """
Return safe compact server diagnostics (status, active jobs, uptime, memory) with no sensitive payloads.

Returns:
    A dict including: status, uptime_seconds, pid, stateless_http, json_response,
    active_jobs, retained_jobs, active_uploads, max_rss_mb, cwd, upload_dir,
    auth_required.
"""


screenshot_doc = """
Capture a screenshot of the host's display and return the image to the model inline.

By default the full screen is captured and the image is returned as a native MCP
image content block so you can actually see it. The tool writes the image to disk
on the host and also returns metadata. The capture is offloaded off the event loop.

Backends are auto-detected and tried in priority order (scrot, maim, grim,
gnome-screenshot, ImageMagick `import`, then an `xwd`+`ffmpeg` fallback for X11)
until one succeeds, so no particular tool needs to be installed. Use `backend` to
force a specific one.

Args:
    path: Destination file. Relative paths resolve against the server's working
        directory. The extension selects the format (default .png). Omit to write
        a unique screenshot-<UTC timestamp>-<random>.png in the working directory.
    region: Optional [x, y, width, height] rectangle to capture instead of the
        whole screen. x/y must be >= 0; width/height must be > 0.
    backend: Force a named backend ("scrot", "maim", "grim", "gnome-screenshot",
        "import", "xwd+ffmpeg"). Unknown or failing backends raise a clear error.
    display: Optional X11 DISPLAY override (e.g. ":1") for the capture process.
    inline: When true (default) include the image in the response; when false,
        return metadata only.
    timeout_seconds: Per-backend command timeout in seconds (default 20).

Returns:
    An MCP CallToolResult whose `content` is a text block of pretty-printed JSON
    metadata (and, when inline and the file was written, an `image` block with the
    base64 PNG/JPEG bytes), and whose `structuredContent` is the same metadata
    dict (without the image payload). Metadata keys: path (absolute), bytes,
    format, mime_type, width/height (PNG only), backend (the one that succeeded),
    region, inline, display, duration_seconds.

Security: a screenshot captures whatever is on screen, which may include
sensitive data (passwords, tokens, private messages). Treat captured images as
secret.
"""


# --------------------------------------------------------------------------
# Server construction
# --------------------------------------------------------------------------
_UPLOAD_PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Remote Shell — File Upload</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #f6f7f9;
    --card: #ffffff;
    --text: #16181d;
    --muted: #5b6472;
    --line: #dfe3e9;
    --accent: #2563eb;
    --accent-text: #ffffff;
    --ok: #15803d;
    --err: #b91c1c;
    --skip: #a16207;
    --code: #eef1f5;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f1218;
      --card: #171b23;
      --text: #e8ebf0;
      --muted: #9aa4b2;
      --line: #2a3140;
      --accent: #3b82f6;
      --accent-text: #ffffff;
      --ok: #4ade80;
      --err: #f87171;
      --skip: #facc15;
      --code: #222834;
    }
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  main { max-width: 760px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 1.6rem; margin: 0 0 6px; letter-spacing: -0.02em; }
  h2 { font-size: 1.05rem; margin: 0 0 12px; }
  .sub { color: var(--muted); margin: 0 0 24px; }
  code { background: var(--code); padding: 1px 5px; border-radius: 4px; font-size: 0.9em; }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 18px;
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.04);
  }
  label { display: block; font-weight: 600; margin: 16px 0 6px; }
  label:first-child { margin-top: 0; }
  input[type=text], input[type=password] {
    width: 100%;
    padding: 10px 12px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--bg);
    color: var(--text);
    font: inherit;
  }
  input[type=text]:focus, input[type=password]:focus {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
    border-color: transparent;
  }
  .hint { color: var(--muted); font-size: 0.85rem; margin: 6px 0 0; }
  .check { display: flex; align-items: center; gap: 8px; font-weight: 500; margin-top: 18px; }
  .drop {
    border: 2px dashed var(--line);
    border-radius: 10px;
    padding: 22px;
    text-align: center;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 4px;
    transition: border-color .15s, background .15s;
  }
  .drop:hover, .drop:focus, .drop.over {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 7%, transparent);
    outline: none;
  }
  .drop span { color: var(--muted); font-size: 0.9rem; word-break: break-word; }
  button {
    margin-top: 20px;
    width: 100%;
    padding: 11px 16px;
    border: 0;
    border-radius: 8px;
    background: var(--accent);
    color: var(--accent-text);
    font: inherit;
    font-weight: 600;
    cursor: pointer;
  }
  button:disabled { opacity: .6; cursor: progress; }
  .bar { height: 8px; background: var(--code); border-radius: 999px; overflow: hidden; margin-bottom: 14px; }
  .bar > div { height: 100%; width: 0; background: var(--accent); transition: width .15s; }
  ul { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; }
  li { padding: 9px 11px; border-radius: 8px; background: var(--bg); border: 1px solid var(--line); word-break: break-word; }
  li.ok { color: var(--ok); }
  li.err { color: var(--err); }
  li.skip { color: var(--skip); }
  .msg { margin: 14px 0 0; color: var(--err); min-height: 1.2em; }
</style>
</head>
<body>
<main>
  <h1>Upload files</h1>
  <p class="sub">Save files onto this server. The MCP endpoint remains at <code>/mcp</code>.</p>

  <section class="card">
    <label for="token">Bearer token <span id="tokenHint" class="hint"></span></label>
    <input id="token" type="password" autocomplete="off" spellcheck="false" placeholder="Only needed when auth is enabled">
    <p class="hint">Kept in this browser only (localStorage).</p>

    <label for="folder">Destination folder</label>
    <input id="folder" type="text" spellcheck="false" placeholder="/kaggle/working/uploads">
    <p class="hint">Absolute, or relative to the server's working directory. You can change it for each upload.</p>

    <label>Files</label>
    <div id="drop" class="drop" tabindex="0" role="button" aria-label="Choose or drop files">
      <input id="file" type="file" multiple hidden>
      <strong>Choose files</strong>
      <span id="dropText">or drag and drop them here</span>
    </div>

    <label for="filename" id="filenameLabel" hidden>File name</label>
    <input id="filename" type="text" spellcheck="false" hidden>
    <p class="hint" id="filenameHint" hidden>Rename the file if you like; it is saved inside the folder above.</p>

    <label class="check"><input id="overwrite" type="checkbox"> Overwrite existing files</label>

    <button id="upload" type="button">Upload</button>
    <p class="msg" id="msg" role="status"></p>
  </section>

  <section id="status" class="card" hidden>
    <h2>Progress</h2>
    <div class="bar"><div id="bar"></div></div>
    <ul id="results"></ul>
  </section>
</main>
<script>
(function () {
  "use strict";

  var TOKEN_KEY = "mcp-shell-token";
  var DEFAULT_FOLDER = "/kaggle/working/uploads";

  var $ = function (id) { return document.getElementById(id); };
  var tokenInput = $("token");
  var folderInput = $("folder");
  var fileInput = $("file");
  var filenameInput = $("filename");
  var drop = $("drop");
  var results = $("results");
  var bar = $("bar");
  var msg = $("msg");
  var uploadButton = $("upload");
  var authRequired = false;
  var selectedFiles = [];

  function Skipped(text) { this.message = text; }
  Skipped.prototype = Object.create(Error.prototype);
  Skipped.prototype.constructor = Skipped;

  function rememberToken() {
    try { localStorage.setItem(TOKEN_KEY, tokenInput.value); } catch (e) {}
  }

  try { tokenInput.value = localStorage.getItem(TOKEN_KEY) || ""; } catch (e) {}
  var params = new URLSearchParams(window.location.search);
  if (params.get("token")) {
    tokenInput.value = params.get("token");
    rememberToken();
    params.delete("token");
    var q = params.toString();
    window.history.replaceState(null, "", window.location.pathname + (q ? "?" + q : ""));
  }
  tokenInput.addEventListener("change", rememberToken);

  function authHeaders() {
    var token = tokenInput.value.trim();
    return token ? { "Authorization": "Bearer " + token } : {};
  }

  function formatBytes(n) {
    if (n < 1024) return n + " B";
    var units = ["KB", "MB", "GB", "TB"];
    var value = n / 1024;
    var i = 0;
    while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
    return value.toFixed(value >= 10 ? 0 : 1) + " " + units[i];
  }

  function setMessage(text) { msg.textContent = text || ""; }

  function addResult(text, cls) {
    var li = document.createElement("li");
    li.textContent = text;
    if (cls) li.className = cls;
    results.appendChild(li);
    return li;
  }

  function setFiles(files) {
    selectedFiles = Array.prototype.slice.call(files || []);
    if (selectedFiles.length === 1) {
      filenameInput.hidden = false;
      $("filenameLabel").hidden = false;
      $("filenameHint").hidden = false;
      filenameInput.value = selectedFiles[0].name;
    } else {
      filenameInput.hidden = true;
      $("filenameLabel").hidden = true;
      $("filenameHint").hidden = true;
      filenameInput.value = "";
    }
    $("dropText").textContent = selectedFiles.length
      ? selectedFiles.map(function (f) { return f.name; }).join(", ")
      : "or drag and drop them here";
  }

  fileInput.addEventListener("change", function () { setFiles(fileInput.files); });
  drop.addEventListener("click", function () { fileInput.click(); });
  drop.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  ["dragenter", "dragover"].forEach(function (name) {
    drop.addEventListener(name, function (e) { e.preventDefault(); drop.classList.add("over"); });
  });
  ["dragleave", "drop"].forEach(function (name) {
    drop.addEventListener(name, function (e) { e.preventDefault(); drop.classList.remove("over"); });
  });
  drop.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files) setFiles(e.dataTransfer.files);
  });

  async function loadConfig() {
    try {
      var res = await fetch("/health", { headers: { "Accept": "application/json" } });
      if (res.ok) {
        var cfg = await res.json();
        authRequired = !!cfg.auth_required;
        var folder = cfg.upload_dir || DEFAULT_FOLDER;
        folderInput.value = folder;
        folderInput.placeholder = folder;
      }
    } catch (e) {}
    if (!folderInput.value) folderInput.value = DEFAULT_FOLDER;
    $("tokenHint").textContent = authRequired ? "(required)" : "(not required)";
  }

  async function checkTarget(directory, filename) {
    var res = await fetch("/api/check", {
      method: "POST",
      headers: Object.assign({ "Content-Type": "application/json" }, authHeaders()),
      body: JSON.stringify({ directory: directory, filename: filename })
    });
    var data = {};
    try { data = await res.json(); } catch (e) {}
    if (res.status === 401) throw new Error("Unauthorized — check the bearer token.");
    if (!res.ok || !data.ok) throw new Error(data.message || ("Could not check the destination (" + res.status + ")"));
    return data;
  }

  function uploadFile(file, directory, filename, options, onProgress) {
    return new Promise(function (resolve, reject) {
      var query = new URLSearchParams({
        directory: directory,
        filename: filename,
        create_dirs: options.createDirs ? "1" : "0",
        overwrite: options.overwrite ? "1" : "0"
      });
      var xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/upload?" + query.toString());
      var token = tokenInput.value.trim();
      if (token) xhr.setRequestHeader("Authorization", "Bearer " + token);
      xhr.upload.onprogress = function (e) {
        if (e.lengthComputable) onProgress(e.loaded / e.total);
      };
      xhr.onload = function () {
        var data = {};
        try { data = JSON.parse(xhr.responseText); } catch (e) {}
        if (xhr.status === 401) return reject(new Error("Unauthorized — check the bearer token."));
        if (xhr.status >= 200 && xhr.status < 300 && data.ok) return resolve(data);
        var err = new Error(data.message || data.error || ("Upload failed (" + xhr.status + ")"));
        err.status = xhr.status;
        err.data = data;
        reject(err);
      };
      xhr.onerror = function () { reject(new Error("Network error during upload.")); };
      xhr.send(file);
    });
  }

  async function uploadWithPrompts(file, directory, filename, onProgress) {
    var createDirs = false;
    var overwrite = $("overwrite").checked;

    for (var attempt = 0; attempt < 3; attempt++) {
      var info = await checkTarget(directory, filename);
      if (info.parent_is_file) throw new Error("Destination is not a folder: " + info.directory);
      if (!info.parent_exists) {
        if (!window.confirm("Destination folder does not exist:\n\n" + info.directory + "\n\nCreate it recursively?")) {
          throw new Skipped("skipped — folder was not created");
        }
        createDirs = true;
      }
      if (info.target_is_dir) throw new Error(info.path + " is a directory");
      if (info.target_exists && !overwrite) {
        if (!window.confirm(info.path + " already exists.\n\nOverwrite it?")) {
          throw new Skipped("skipped — existing file was not overwritten");
        }
        overwrite = true;
      }

      try {
        return await uploadFile(file, directory, filename, { createDirs: createDirs, overwrite: overwrite }, onProgress);
      } catch (err) {
        if (err.status === 409 && err.data && err.data.error === "parent_missing" && !createDirs) {
          if (!window.confirm("Destination folder does not exist:\n\n" + (err.data.directory || directory) + "\n\nCreate it recursively and retry?")) {
            throw new Skipped("skipped — folder was not created");
          }
          createDirs = true;
          continue;
        }
        if (err.status === 409 && err.data && err.data.error === "file_exists" && !overwrite) {
          if (!window.confirm((err.data.path || filename) + " already exists.\n\nOverwrite it?")) {
            throw new Skipped("skipped — existing file was not overwritten");
          }
          overwrite = true;
          continue;
        }
        throw err;
      }
    }
    throw new Error("gave up after repeated destination conflicts");
  }

  async function startUpload() {
    setMessage("");
    results.innerHTML = "";
    bar.style.width = "0";

    if (!selectedFiles.length) {
      setMessage("Choose at least one file first.");
      return;
    }
    if (authRequired && !tokenInput.value.trim()) {
      setMessage("Enter the bearer token (it is printed in the server logs).");
      return;
    }

    var directory = folderInput.value.trim() || DEFAULT_FOLDER;
    var total = selectedFiles.length;
    $("status").hidden = false;
    uploadButton.disabled = true;

    try {
      for (var i = 0; i < total; i++) {
        var file = selectedFiles[i];
        var filename = total === 1
          ? (filenameInput.value.trim() || file.name)
          : file.name;
        var row = addResult(filename + " — uploading…", "");

        try {
          var result = await uploadWithPrompts(file, directory, filename, function (p) {
            bar.style.width = Math.round(((i + p) / total) * 100) + "%";
          });
          row.className = "ok";
          row.textContent = result.path + " — " + formatBytes(result.bytes) +
            (result.overwritten ? " — overwritten" : "") +
            " — sha256 " + result.sha256.slice(0, 16) + "…";
        } catch (err) {
          if (err instanceof Skipped) {
            row.className = "skip";
            row.textContent = filename + " — " + err.message;
          } else {
            row.className = "err";
            row.textContent = filename + " — " + (err.message || String(err));
          }
        }
      }
      bar.style.width = "100%";
    } finally {
      uploadButton.disabled = false;
    }
  }

  uploadButton.addEventListener("click", startUpload);
  loadConfig();
})();
</script>
</body>
</html>
"""


def _parse_bool(value: Any, default: bool = False) -> bool:
    """Parse a query-string boolean (``1/true/yes/on``)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _transport_security(cfg: Config) -> TransportSecuritySettings:
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"]
        + [h for host in cfg.allowed_hosts for h in (host, f"{host}:*")],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]
        + [o for host in cfg.allowed_hosts for o in (f"https://{host}", f"http://{host}")],
    )


def create_service(cfg: Config | None = None) -> ShellService:
    """Create a shell service (config + registry + reaper) for a server."""
    return ShellService(cfg if cfg is not None else Config())


def build_server(service: ShellService) -> FastMCP:
    """Create an MCP server exposing the shell + job-management tools."""
    server = FastMCP(
        name="shell-exec-server",
        instructions=(
            "Executes shell commands as non-blocking background jobs. "
            "run_shell_command returns quickly for short commands and a job_id for "
            "long-running ones; use get_job / list_jobs / terminate_job to manage jobs. "
            "Set exec_order (1, 2, 3, ...) when issuing a batch of calls that must run "
            "in sequence instead of racing; -1 (default) runs in parallel."
        ),
        host=service.cfg.host,
        port=service.cfg.port,
        transport_security=_transport_security(service.cfg),
        stateless_http=service.cfg.stateless_http,
        json_response=service.cfg.json_response,
        # The SDK default is 4 MiB per HTTP request body. A chunk of UPLOAD_CHUNK_MAX_BYTES
        # is about 11 MiB once base64-encoded, so raise the limit to fit one chunk plus JSON
        # framing. It stays finite, so one request still cannot exhaust memory.
        max_request_body_size=MCP_MAX_REQUEST_BODY_BYTES,
    )
    server.add_tool(service.run_shell_command, description=run_shell_command_doc)
    server.add_tool(service.get_job, description=get_job_doc)
    server.add_tool(service.list_jobs, description=list_jobs_doc)
    server.add_tool(service.terminate_job, description=terminate_job_doc)
    server.add_tool(service.cleanup_jobs, description=cleanup_jobs_doc)
    server.add_tool(service.get_diagnostics, description=get_diagnostics_doc)
    server.add_tool(service.upload_file, description=upload_file_doc)
    server.add_tool(service.write_file, description=write_file_doc)
    server.add_tool(service.edit_file, description=edit_file_doc)
    server.add_tool(service.append_file, description=append_file_doc)
    server.add_tool(service.download_file, description=download_file_doc)
    server.add_tool(service.begin_upload, description=begin_upload_doc)
    server.add_tool(service.upload_chunk, description=upload_chunk_doc)
    server.add_tool(service.finish_upload, description=finish_upload_doc)
    server.add_tool(service.abort_upload, description=abort_upload_doc)
    server.add_tool(service.file_sha256, description=file_sha256_doc)
    server.add_tool(service.git_push, description=git_push_doc)
    server.add_tool(service.screenshot, description=screenshot_doc)
    server.shell_service = service  # type: ignore[attr-defined]
    return server


# --------------------------------------------------------------------------
# Bearer-token auth middleware for the HTTP transport
# --------------------------------------------------------------------------
class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Bearer-token gate bound to the *app's own* config, not a module global."""

    def __init__(self, app, cfg: Config) -> None:
        super().__init__(app)
        self._cfg = cfg

    async def dispatch(self, request: Request, call_next):
        cfg = self._cfg
        path = request.url.path
        if (
            cfg.no_auth
            or request.method == "OPTIONS"
            or path == "/health"
            # The upload page itself is public; its write APIs stay token-gated.
            or (path == "/" and request.method in ("GET", "HEAD"))
        ):
            return await call_next(request)

        auth = request.headers.get("authorization", "")
        expected = f"Bearer {cfg.token}"
        if not secrets.compare_digest(auth, expected):
            log.warning("AUTH REJECTED | path=%s | client=%s", request.url.path, request.client)
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


def build_app(cfg: Config):
    """Build the Starlette ASGI app (MCP transport + upload page + auth) for ``cfg``."""
    global CFG, SERVICE
    CFG = cfg
    service = create_service(cfg)
    SERVICE = service
    service.start_reaper()
    app = build_server(service).streamable_http_app()
    app.state.shell_service = service

    async def health_endpoint(request: Request) -> JSONResponse:
        return JSONResponse(service._get_diagnostics())

    async def index_endpoint(request: Request) -> HTMLResponse:
        return HTMLResponse(_UPLOAD_PAGE_HTML)

    async def check_upload_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            payload = None
        if not isinstance(payload, dict):
            return JSONResponse(
                {"ok": False, "error": "invalid_request", "message": "Expected a JSON object."},
                status_code=400,
            )
        try:
            info = await asyncio.to_thread(
                service.inspect_upload_target, payload.get("directory"), payload.get("filename")
            )
        except (ValueError, OSError) as e:
            return JSONResponse({"ok": False, "error": "invalid", "message": str(e)}, status_code=400)
        return JSONResponse({"ok": True, **info})

    async def upload_endpoint(request: Request) -> JSONResponse:
        query = request.query_params
        try:
            folder, target = await asyncio.to_thread(
                service.resolve_upload_target, query.get("directory"), query.get("filename")
            )
        except (ValueError, OSError) as e:
            return JSONResponse({"ok": False, "error": "invalid", "message": str(e)}, status_code=400)

        create_dirs = _parse_bool(query.get("create_dirs"))
        overwrite = _parse_bool(query.get("overwrite"))

        if os.path.exists(folder) and not os.path.isdir(folder):
            return JSONResponse(
                {
                    "ok": False,
                    "error": "parent_not_directory",
                    "directory": folder,
                    "message": f"Destination is not a folder: {folder}",
                },
                status_code=409,
            )
        if not os.path.isdir(folder):
            if not create_dirs:
                return JSONResponse(
                    {
                        "ok": False,
                        "error": "parent_missing",
                        "directory": folder,
                        "message": f"Destination folder does not exist: {folder}. Create it recursively and retry?",
                    },
                    status_code=409,
                )
            try:
                await asyncio.to_thread(os.makedirs, folder, 0o777, True)
            except OSError as e:
                return JSONResponse(
                    {"ok": False, "error": "mkdir_failed", "message": f"Could not create {folder}: {e}"},
                    status_code=400,
                )

        if os.path.isdir(target):
            return JSONResponse(
                {"ok": False, "error": "target_is_directory", "message": f"{target} is a directory"},
                status_code=400,
            )
        existed = os.path.exists(target)
        if existed and not overwrite:
            return JSONResponse(
                {
                    "ok": False,
                    "error": "file_exists",
                    "path": target,
                    "message": f"{target} already exists. Overwrite it?",
                },
                status_code=409,
            )

        tmp = f"{target}.part-{uuid.uuid4().hex[:8]}"
        digest = hashlib.sha256()
        size = 0
        try:
            async with await anyio.open_file(tmp, "wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    digest.update(chunk)
                    size += len(chunk)
                    await fh.write(chunk)
                await fh.flush()
                await asyncio.to_thread(os.fsync, fh.wrapped.fileno())
            os.replace(tmp, target)
        except BaseException:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            raise

        sha = digest.hexdigest()
        req_log.info("WEB UPLOAD  | path=%s | bytes=%d | overwritten=%s", target, size, existed)
        return JSONResponse(
            {"ok": True, "path": target, "bytes": size, "sha256": sha, "overwritten": existed}
        )

    app.add_route("/", index_endpoint, methods=["GET"])
    app.add_route("/api/check", check_upload_endpoint, methods=["POST"])
    app.add_route("/api/upload", upload_endpoint, methods=["POST"])
    app.add_route("/health", health_endpoint, methods=["GET"])
    app.add_middleware(BearerAuthMiddleware, cfg)
    return app


def main() -> None:
    cfg = parse_args()
    # Apply the selected logging setup before any startup line is emitted.
    configure_logging(cfg.log_level, cfg.log_file, sdk_debug=cfg.sdk_debug, debug_payloads=cfg.debug_payloads)
    log.info("Starting MCP shell server on http://%s:%s/mcp", cfg.host, cfg.port)
    log.info("Web upload page: http://%s:%s/ (default folder: %s)", cfg.host, cfg.port, cfg.upload_dir)
    log.info("Log level: %s%s", _log_level_name(cfg.log_level), f" -> {cfg.log_file}" if cfg.log_file else "")
    log.info("HTTP transport: %s | JSON response: %s", "stateless" if cfg.stateless_http else "stateful", cfg.json_response)
    if cfg.sdk_debug or cfg.debug_payloads:
        log.warning("Verbose wire/payload debug enabled: sdk_debug=%s, debug_payloads=%s", cfg.sdk_debug, cfg.debug_payloads)
    log.info("Working directory for commands: %s", cfg.cwd)
    log.info(
        "Sync wait window: %ss | max runtime: %s | retention: %ss",
        _resolve_wait_seconds(cfg, None), cfg.max_runtime_seconds or "unlimited", cfg.job_retention_seconds,
    )
    if cfg.no_auth:
        log.warning("AUTH DISABLED — anyone who can reach this server can run shell commands!")
    else:
        log.info("Auth token (send as 'Authorization: Bearer <token>'): %s", cfg.token)
    if cfg.host not in ("127.0.0.1", "localhost"):
        log.warning(
            "Bound to %s (not localhost). Make sure this is on a trusted network/firewall.",
            cfg.host,
        )

    app = build_app(cfg)
    service: ShellService = app.state.shell_service  # type: ignore[attr-defined]

    try:
        import uvicorn

        # log_config=None keeps uvicorn from installing its own stderr/stdout
        # handlers, so everything flows through our single queue handler.
        # access_log=False stops the per-request access line (which uvicorn writes
        # to stdout); errors still surface via the "uvicorn.error" logger, which
        # our root handler captures at the configured level. log_level mirrors the
        # CLI choice so uvicorn's own loggers match (quiet by default).
        uvicorn.run(
            app,
            host=cfg.host,
            port=cfg.port,
            log_config=None,
            access_log=False,
            log_level=_log_level_name(cfg.log_level),
        )
    finally:
        service.shutdown()


# --------------------------------------------------------------------------
# Module-level defaults (backward compatible surface).
# `build_app`/`main` replace these with the CLI-configured equivalents.
# --------------------------------------------------------------------------
CFG = Config()
SERVICE = create_service(CFG)
mcp = build_server(SERVICE)


async def run_shell_command(
    command: str,
    timeout_seconds: float | None = None,
    wait_seconds: float | None = None,
    exec_order: int = -1,
) -> dict[str, Any]:
    """Backward-compatible wrapper around ``mcp_shell_server.SERVICE``."""
    return await SERVICE.run_shell_command(
        command,
        timeout_seconds=timeout_seconds,
        wait_seconds=wait_seconds,
        exec_order=exec_order,
    )


async def get_job(job_id: str, wait_seconds: float = 0.0) -> dict[str, Any]:
    return await SERVICE.get_job(job_id, wait_seconds=wait_seconds)


async def list_jobs() -> dict[str, Any]:
    return await SERVICE.list_jobs()


async def terminate_job(job_id: str, grace_seconds: float = 2.0) -> dict[str, Any]:
    return await SERVICE.terminate_job(job_id, grace_seconds=grace_seconds)


async def cleanup_jobs(older_than_seconds: float | None = None) -> dict[str, Any]:
    return await SERVICE.cleanup_jobs(older_than_seconds)


async def get_diagnostics() -> dict[str, Any]:
    return await SERVICE.get_diagnostics()



async def write_file(path: str, content: str, overwrite: bool = False) -> dict[str, Any]:
    return await SERVICE.write_file(path, content, overwrite=overwrite)


async def edit_file(
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    expected_sha256: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    return await SERVICE.edit_file(
        path,
        old_string,
        new_string,
        replace_all=replace_all,
        expected_sha256=expected_sha256,
        dry_run=dry_run,
    )


async def append_file(path: str, content: str, create: bool = True) -> dict[str, Any]:
    return await SERVICE.append_file(path, content, create=create)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Shutting down.")
        sys.exit(0)