#!/usr/bin/env bash
# Run the simulated submission workbench on the local Linux loopback interface.
source "$(dirname -- "${BASH_SOURCE[0]}")/_shell.sh"

usage() {
    printf '%s\n' 'Usage: sudo bash scripts/run_submission_preview.sh --rootfs DIR [--python PYTHON] [--port PORT]' \
        '  -r, --rootfs DIR      Prepared Bubblewrap root filesystem (or ATC_SUBMISSION_ROOTFS)' \
        '  -p, --python PYTHON   Python with atc_tools[service] installed (default: python3)' \
        '  -P, --port PORT       Loopback port (default: 18766)' \
        '  -h, --help            Show this help'
}

parsed=$(parse_options 'r:p:P:h' 'rootfs:,python:,port:,help' "$@") || exit 2
eval "set -- $parsed"
rootfs=${ATC_SUBMISSION_ROOTFS:-} python=python3 port=18766
while true; do
    case "$1" in
        -r|--rootfs) rootfs=$2; shift 2 ;;
        -p|--python) python=$2; shift 2 ;;
        -P|--port) port=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
    esac
done

[[ $# == 0 ]] || fail 'Unexpected positional arguments.'
[[ $(uname -s) == Linux ]] || fail 'Run this script on Linux or in WSL 2.'
[[ $EUID == 0 ]] || fail 'Run with sudo, or use wsl -u root.'
[[ -n $rootfs && -d $rootfs ]] || fail 'Pass a prepared sandbox filesystem with --rootfs.'
[[ $port =~ ^[1-9][0-9]{3,4}$ ]] && (( port >= 1024 && port <= 65535 )) \
    || fail 'Choose a loopback port between 1024 and 65535.'
rootfs=$(realpath -- "$rootfs")
[[ -x $rootfs/usr/bin/g++ ]] || fail 'The sandbox filesystem is missing /usr/bin/g++.'
python=$(command -v -- "$python") || fail 'Python executable not found.'
# Preserve the final symlink so Python retains its virtual environment.
python=$(realpath -s -- "$python")
export PATH=/usr/sbin:/usr/bin:/sbin:/bin

"$python" -I - "$port" <<'PY'
import socket
import sys

with socket.socket() as listener:
    try:
        listener.bind(("127.0.0.1", int(sys.argv[1])))
    except OSError as error:
        raise SystemExit(f"Could not use loopback port {sys.argv[1]}: {error}") from error
PY

umask 077
preview=$(mktemp -d /tmp/atc-submission-preview.XXXXXX)
chmod 0711 "$preview"
if ! command -v bwrap >/dev/null; then
    [[ -x $rootfs/usr/bin/bwrap ]] || fail 'Install Bubblewrap on the host or include it in the sandbox filesystem.'
    install -d -m 0755 "$preview/bin"
    ln -s -- "$rootfs/usr/bin/bwrap" "$preview/bin/bwrap"
    export PATH="$preview/bin:$PATH"
fi

unset ASCEND_VISIBLE_DEVICES
export ATC_SIMULATE_COMPILE=1 ATC_BROWSER_SECURE_COOKIES=0 ATC_RUN_AS_ROOT=0
export ATC_DATA_DIR="$preview/data" ATC_SUBMISSION_ROOTFS="$rootfs"
export ATC_SUBMISSION_POLICY="$preview/policy.json" ATC_SUBMISSION_ARCHIVE="$preview/archive"
export ATC_CPU_SLOTS=1 ATC_COMPILE_SLOTS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
install -d -m 0711 -o 10001 -g 10001 "$ATC_DATA_DIR" "$ATC_DATA_DIR/runs"
printf '%s\n' '{"classification":{"threshold":1.0},"detection":{"threshold":1.0},"semantic_segmentation":{"threshold":1.0},"instance_segmentation":{"threshold":1.0}}' > "$ATC_SUBMISSION_POLICY"
chgrp 10001 "$ATC_SUBMISSION_POLICY"
chmod 0640 "$ATC_SUBMISSION_POLICY"

service=(setpriv --reuid=10001 --regid=10001 --clear-groups)
caps=+setuid,+setgid,+chown,+dac_override,+fowner,+kill
"${service[@]}" --no-new-privs -- "$python" -I - > "$preview/login" <<'PY'
from importlib.resources import files
from secrets import token_urlsafe

from atc_service.config import Settings
from atc_service.sessions import set_browser_password
from atc_service.store import Store

if not files("atc_service").joinpath("web", "dist", "index.html").is_file():
    raise SystemExit("Build the WebUI first: npm --prefix frontend ci && npm --prefix frontend run build")
store = Store(Settings.from_env())
store.migrate()
password = token_urlsafe(18)
set_browser_password(store, "demo", password)
print("Username  demo")
print(f"Password  {password}")
PY

"${service[@]}" --inh-caps="$caps" --ambient-caps="$caps" -- "$python" -I -c '
from atc_service.config import Settings
from atc_service.worker import run_worker
run_worker(Settings.from_env())
' > "$preview/scheduler.log" 2>&1 &
scheduler=$!
trap 'kill "$scheduler" ${api:+"$api"} 2>/dev/null || true; wait "$scheduler" ${api:+"$api"} 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"${service[@]}" --no-new-privs -- "$python" -I -c '
import sys
import uvicorn
from atc_service.api import create_app
from atc_service.config import Settings
uvicorn.run(create_app(Settings.from_env()), host="127.0.0.1", port=int(sys.argv[1]))
' "$port" > "$preview/api.log" 2>&1 &
api=$!

if ! "$python" -I - "$port" <<'PY'
from http.client import HTTPConnection, HTTPException
from time import monotonic, sleep
import sys

deadline = monotonic() + 20
while monotonic() < deadline:
    connection = HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=1)
    try:
        connection.request("GET", "/readyz")
        if connection.getresponse().status == 200:
            break
    except (OSError, HTTPException):
        pass
    finally:
        connection.close()
    sleep(0.25)
else:
    raise SystemExit("The preview did not become ready.")
PY
then
    fail "Preview startup failed. See $preview/api.log and $preview/scheduler.log."
fi

printf 'ATC submission preview at http://127.0.0.1:%s/\n' "$port"
cat -- "$preview/login"
rm -- "$preview/login"
printf 'Run data and logs  %s\nPress Ctrl+C to stop the preview.\n' "$preview"
wait -n "$scheduler" "$api" || fail "A preview process exited. See $preview for logs."
fail "A preview process stopped. See $preview for logs."
