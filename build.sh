#!/usr/bin/env bash
#
# build.sh — build self-contained executables for the remote shell MCP server.
#
# Two targets are supported:
#
#   * native (default)  A single ELF for the build host's libc (glibc on most
#                       x86_64 distros). Bundles the Python interpreter and every
#                       runtime dependency (mcp, starlette, uvicorn, anyio, httpx,
#                       pydantic, ...). Copy it to a comparable x86_64 Linux host
#                       and run it directly.
#
#   * musl static       A fully static (static-pie) binary built on Alpine/musl
#                       with PyInstaller + staticx. It needs no libc, no loader
#                       and no shared libraries at all, so the same file runs on
#                       musl systems (Alpine, ...) AND on glibc systems. This
#                       target is built inside a container, so it needs Docker
#                       (or Podman) on the build host.
#
#   ./build.sh              # native binary            -> dist/mcp-shell-server
#   ./build.sh --musl       # static musl binary       -> dist/mcp-shell-server-static
#   ./build.sh --all        # both
#
# Both binaries are the *whole* application: the exact same CLI and behaviour as
# `python mcp_shell_server.py` — MCP transport at /mcp, upload page at /, and
# /health.
#
# How it works:
#   native : an isolated virtualenv (default .build-venv) is populated from
#            requirements.txt plus PyInstaller, then `pyinstaller --onefile`.
#   musl   : a python:3.12-alpine container installs requirements.txt, PyInstaller
#            and staticx; PyInstaller produces a musl-linked binary and staticx
#            wraps it into one genuinely static executable.
#
# Native portability: like any glibc-linked binary it uses the host's libc/ld.so
# (present on every distro) and runs on glibc >= the build machine's. Build on
# (or below) the glibc version of the oldest target, e.g.:
#   docker run --rm -v "$PWD:/src" -w /src python:3.12-slim-bookworm ./build.sh
# The static --musl binary has no such constraint and runs anywhere on x86_64.

set -euo pipefail

# ---- defaults -------------------------------------------------------------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR"
NAME="mcp-shell-server"
ENTRY="mcp_shell_server.py"
OUTDIR="$ROOT/dist"
VENV_DIR="$ROOT/.build-venv"
WORKDIR="$ROOT/.build"
PYTHON_BIN="${PYTHON:-python3}"
PYINSTALLER_VERSION="${PYINSTALLER_VERSION:-6.22.3}"
MUSL_IMAGE="${MUSL_IMAGE:-python:3.12-alpine}"
DOCKER_BIN="${DOCKER:-}"
ISOLATED=1
SMOKE=1
DO_CLEAN=0
VERBOSE=0
BUILD_NATIVE=0
BUILD_MUSL=0

usage() {
    cat <<EOF
Build self-contained $NAME binaries for x86_64 Linux.

Usage: $(basename "$0") [options]

Targets (default: --native):
  --native             Build the native binary for this host's libc (glibc).
  --musl               Build a fully static (static-pie) binary on Alpine/musl
                       via Docker; the result also runs on glibc hosts.
  --all                Build both.

Options:
  --name NAME          Native binary name (default: $NAME)
  --musl-name NAME     Static binary name (default: <name>-static)
  --outdir DIR         Output directory (default: $OUTDIR)
  --python PATH        Interpreter used to create the native build venv
                       (default: $PYTHON_BIN, overridable with the PYTHON env var)
  --venv DIR           Build virtualenv location (default: $VENV_DIR)
  --musl-image IMAGE   Container image for the musl build (default: $MUSL_IMAGE)
  --no-isolated        Do not create a venv; build natively with --python as-is
                       (requires requirements.txt + PyInstaller already installed).
  --no-smoke           Skip the post-build smoke test.
  --clean              Remove the build venv and work directory first.
  -v, --verbose        Show full PyInstaller output.
  -h, --help           Show this help.

Environment:
  PYTHON                 Interpreter for the native build venv (same as --python).
  PYINSTALLER_VERSION    PyInstaller version to pin (default: $PYINSTALLER_VERSION).
  MUSL_IMAGE             Container image for --musl (same as --musl-image).
  DOCKER                 Container CLI to use (docker/podman/nerdctl; auto-detected).

Output:
  $OUTDIR/$NAME             (native)
  $OUTDIR/<musl-name>       (static, default ${NAME}-static)
EOF
}

log()  { printf '\033[1;34m[build]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[build]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[build]\033[0m %s\n' "$*" >&2; exit 1; }

# ---- args -----------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --native)       BUILD_NATIVE=1; shift ;;
        --musl)         BUILD_MUSL=1; shift ;;
        --all)          BUILD_NATIVE=1; BUILD_MUSL=1; shift ;;
        --name)         NAME="${2:?--name needs a value}"; shift 2 ;;
        --musl-name)    MUSL_NAME="${2:?--musl-name needs a value}"; shift 2 ;;
        --outdir)       OUTDIR="${2:?--outdir needs a value}"; shift 2 ;;
        --python)       PYTHON_BIN="${2:?--python needs a value}"; shift 2 ;;
        --venv)         VENV_DIR="${2:?--venv needs a value}"; shift 2 ;;
        --musl-image)   MUSL_IMAGE="${2:?--musl-image needs a value}"; shift 2 ;;
        --no-isolated)  ISOLATED=0; shift ;;
        --no-smoke)     SMOKE=0; shift ;;
        --clean)        DO_CLEAN=1; shift ;;
        -v|--verbose)   VERBOSE=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "unknown option: $1 (try --help)" ;;
    esac
done

if [ "$BUILD_NATIVE" -eq 0 ] && [ "$BUILD_MUSL" -eq 0 ]; then
    BUILD_NATIVE=1
fi
MUSL_NAME="${MUSL_NAME:-$NAME-static}"

[ -f "$ROOT/$ENTRY" ] || die "entrypoint not found: $ROOT/$ENTRY"

if [ "$DO_CLEAN" -eq 1 ]; then
    log "cleaning $VENV_DIR and $WORKDIR"
    rm -rf -- "$VENV_DIR" "$WORKDIR"
fi

[ -d "$OUTDIR" ] || mkdir -p "$OUTDIR"
OUTDIR_ABS="$(cd -- "$OUTDIR" && pwd)"

# Shared PyInstaller flags. Dynamic imports static analysis cannot see:
#   * uvicorn selects loop/protocol/lifespan implementations at runtime.
#   * anyio picks its event-loop backend at runtime and needs submodules collected.
#   * uvicorn.logging is referenced by name via logging.config.
# certifi's CA bundle is a data file, so it is collected explicitly.
PYI_FLAGS=(
    --onefile --console
    --collect-submodules uvicorn
    --collect-submodules anyio
    --collect-data certifi
    --hidden-import anyio._backends._asyncio
    --hidden-import uvicorn.logging
    --hidden-import uvicorn.loops.auto
    --hidden-import uvicorn.loops.asyncio
    --hidden-import uvicorn.protocols.http.auto
    --hidden-import uvicorn.protocols.http.h11_impl
    --hidden-import uvicorn.protocols.websockets.auto
    --hidden-import uvicorn.lifespan.on
    --hidden-import uvicorn.lifespan.off
)
if [ "$VERBOSE" -eq 1 ]; then PYI_LOG_LEVEL="INFO"; else PYI_LOG_LEVEL="WARN"; fi

# ---- smoke test -----------------------------------------------------------
# Prove a frozen binary really is the whole application: it answers --help and
# serves /health on a free port with no Python environment involved.
smoke_test_bin() {
    local bin="$1" label="$2"
    log "smoke test ($label): --help"
    "$bin" --help >/dev/null || die "$label binary failed to print --help"

    local port tmpd srv_pid i health
    port="$("$PYTHON_BIN" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    tmpd="$(mktemp -d)"
    log "smoke test ($label): serving on 127.0.0.1:$port"
    "$bin" --no-auth --port "$port" --cwd "$tmpd" --log-level error >"$tmpd/server.log" 2>&1 &
    srv_pid=$!
    # shellcheck disable=SC2064
    trap "kill $srv_pid 2>/dev/null || true; rm -rf '$tmpd'" EXIT

    health=""
    for i in $(seq 1 50); do
        if ! kill -0 "$srv_pid" 2>/dev/null; then
            cat "$tmpd/server.log" >&2
            die "$label server exited before it became reachable"
        fi
        health="$("$PYTHON_BIN" - "$port" <<'PY' 2>/dev/null || true
import sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=1) as r:
        sys.stdout.write(r.read().decode())
except Exception:
    pass
PY
)"
        [ -n "$health" ] && break
        sleep 0.2
    done

    kill "$srv_pid" 2>/dev/null || true
    wait "$srv_pid" 2>/dev/null || true
    trap - EXIT
    rm -rf "$tmpd"

    [ -n "$health" ] || die "$label smoke test failed: /health did not respond"
    case "$health" in
        *'"status":"ok"'*) : ;;
        *) die "$label smoke test failed: unexpected /health body: $health" ;;
    esac
    log "smoke test passed ($label)"
}

print_result() {
    local bin="$1" label="$2" size
    size="$(du -h "$bin" | cut -f1)"
    printf '\n  %s binary : %s\n' "$label" "$bin"
    printf '  %-13s SHA256  : %s\n' "" "$(sha256sum "$bin" | cut -d' ' -f1)"
    printf '  %-13s Size    : %s\n' "" "$size"
    printf '  %-13s Run it  : %s --host 0.0.0.0 --port 8765 --token <secret>\n' "" "$bin"
}

# ---- native build ---------------------------------------------------------
build_native() {
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        die "python interpreter not found: $PYTHON_BIN"
    fi
    PYTHON_BIN="$(command -v "$PYTHON_BIN")"
    # mcp requires Python >= 3.10.
    if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
        die "$("$PYTHON_BIN" -V 2>&1) is too old; Python 3.10+ is required"
    fi

    local build_py
    if [ "$ISOLATED" -eq 1 ]; then
        if [ ! -x "$VENV_DIR/bin/python" ]; then
            log "creating build venv at $VENV_DIR"
            "$PYTHON_BIN" -m venv "$VENV_DIR" \
                || die "failed to create venv (on Debian/Ubuntu install python3-venv)"
        fi
        build_py="$VENV_DIR/bin/python"
        log "installing pinned dependencies"
        "$build_py" -m pip install --quiet --upgrade pip >/dev/null
        "$build_py" -m pip install --quiet -r "$ROOT/requirements.txt"
        "$build_py" -m pip install --quiet "pyinstaller==$PYINSTALLER_VERSION"
    else
        build_py="$PYTHON_BIN"
        "$build_py" -c 'import PyInstaller' >/dev/null 2>&1 \
            || die "--no-isolated set but PyInstaller is not importable from $build_py"
        log "using interpreter as-is: $build_py"
    fi

    mkdir -p "$WORKDIR"
    log "running PyInstaller (native, this takes a minute)"
    "$build_py" -m PyInstaller --noconfirm --clean --log-level "$PYI_LOG_LEVEL" \
        --distpath "$OUTDIR_ABS" \
        --workpath "$WORKDIR" \
        --specpath "$WORKDIR" \
        --paths "$ROOT" \
        --name "$NAME" \
        "${PYI_FLAGS[@]}" \
        "$ROOT/$ENTRY"

    local bin="$OUTDIR_ABS/$NAME"
    [ -x "$bin" ] || die "native build did not produce an executable at $bin"
    log "built $bin ($(du -h "$bin" | cut -f1))"
    if [ "$SMOKE" -eq 1 ]; then
        smoke_test_bin "$bin" "native"
    fi
    return 0
}

# ---- musl (static) build --------------------------------------------------
build_musl() {
    if [ -z "$DOCKER_BIN" ]; then
        local c
        for c in docker podman nerdctl; do
            if command -v "$c" >/dev/null 2>&1; then DOCKER_BIN="$c"; break; fi
        done
    fi
    [ -n "$DOCKER_BIN" ] || die "--musl needs a container runtime (docker/podman/nerdctl); none found (set DOCKER=...)"
    command -v "$DOCKER_BIN" >/dev/null 2>&1 || die "container runtime not found: $DOCKER_BIN"
    "$DOCKER_BIN" info >/dev/null 2>&1 \
        || die "cannot talk to $DOCKER_BIN (is the daemon running? are you in the docker group?)"

    local uid gid flags_str
    uid="$(id -u)"
    gid="$(id -g)"
    flags_str="${PYI_FLAGS[*]}"

    log "running musl/static build in $MUSL_IMAGE (via $DOCKER_BIN)"
    "$DOCKER_BIN" run --rm -i \
        -v "$ROOT:/src:ro" \
        -v "$OUTDIR_ABS:/out" \
        -e APP_NAME="$MUSL_NAME" \
        -e PYINSTALLER_VERSION="$PYINSTALLER_VERSION" \
        -e PYI_FLAGS="$flags_str" \
        -e PYI_LOG_LEVEL="$PYI_LOG_LEVEL" \
        -e HOST_UID="$uid" \
        -e HOST_GID="$gid" \
        -e PIP_ROOT_USER_ACTION=ignore \
        "$MUSL_IMAGE" sh -s <<'CONTAINER_SCRIPT'
set -eu

copy_src() {
    cp -a /src /work
    cd /work
    rm -rf .venv .build .build-venv dist __pycache__
}

# build-base: gcc/musl-dev for PyInstaller's bootloader and staticx's launcher.
# scons: staticx builds its loader with scons. patchelf: staticx rewrites ELF.
# zlib/zstd/ffi/openssl dev: headers for any sdist that is compiled.
install_build_deps() {
    apk add --no-cache build-base zlib-dev zstd-dev patchelf file scons libffi-dev openssl-dev >/dev/null 2>&1 \
        || apk add --no-cache build-base zlib-dev patchelf file scons libffi-dev >/dev/null 2>&1 \
        || apk add --no-cache build-base zlib-dev patchelf file scons >/dev/null
}

copy_src
install_build_deps

python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet -r requirements.txt
python3 -m pip install --quiet "pyinstaller==$PYINSTALLER_VERSION" staticx

# shellcheck disable=SC2086
pyinstaller --noconfirm --clean --log-level "$PYI_LOG_LEVEL" \
    --distpath dist --workpath build --specpath . \
    --name "$APP_NAME" \
    $PYI_FLAGS \
    mcp_shell_server.py

# staticx bundles the musl loader and the shared libraries the binary needs.
# While wrapping it runs `ldd` over bundled extension modules (e.g. rpds), which
# reports Python symbols as "not found" because they are provided by the main
# executable at runtime; those messages are benign, so only surface real errors.
if ! staticx "dist/$APP_NAME" "/out/$APP_NAME" 2>staticx.err; then
    cat staticx.err >&2
    exit 1
fi
grep -vE '^Error relocating|Unexpected ldd error|^[[:space:]]+(lib|/lib/ld-musl)' staticx.err >&2 || true
rm -f staticx.err

# The container runs as root; hand the artifact back to the invoking user.
if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    chown "$HOST_UID:$HOST_GID" "/out/$APP_NAME"
fi
chmod 755 "/out/$APP_NAME"
CONTAINER_SCRIPT

    local bin="$OUTDIR_ABS/$MUSL_NAME"
    [ -x "$bin" ] || die "musl build did not produce an executable at $bin"
    log "built $bin ($(du -h "$bin" | cut -f1))"
    if [ "$SMOKE" -eq 1 ]; then
        smoke_test_bin "$bin" "musl-static"
    fi
    return 0
}

# ---- main -----------------------------------------------------------------
if [ "$BUILD_NATIVE" -eq 1 ]; then build_native; fi
if [ "$BUILD_MUSL" -eq 1 ]; then build_musl; fi

log "done."
if [ "$BUILD_NATIVE" -eq 1 ]; then print_result "$OUTDIR_ABS/$NAME" "native"; fi
if [ "$BUILD_MUSL" -eq 1 ]; then print_result "$OUTDIR_ABS/$MUSL_NAME" "musl-static"; fi
printf '\n'
