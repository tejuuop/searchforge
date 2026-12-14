#!/usr/bin/env bash
# Container entrypoint: engine-rs (private, 127.0.0.1:8081) + uvicorn (public, $PORT).
#
# - The engine is bound to loopback only; the API is the sole public surface.
# - uvicorn starts only after the engine's /health answers 200.
# - SIGTERM/SIGINT are forwarded to both children; if either child dies, the
#   other is stopped and the container exits with the failing child's status.
set -Eeuo pipefail

ENGINE_PORT=8081
ENGINE_WAIT_SECS="${ENGINE_WAIT_SECS:-30}"
API_DIR="${API_DIR:-/app/api-py}"
export ENGINE_HOST=127.0.0.1
export ENGINE_URL="http://127.0.0.1:${ENGINE_PORT}"

ENGINE_PID=""
API_PID=""

log() { printf '[start.sh] %s\n' "$*" >&2; }

shutdown() {
  local sig="${1:-TERM}"
  trap - TERM INT
  log "received ${sig}; stopping services"
  [[ -n "$API_PID" ]] && kill -TERM "$API_PID" 2>/dev/null || true
  [[ -n "$ENGINE_PID" ]] && kill -TERM "$ENGINE_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  log "stopped"
  exit 0
}
trap 'shutdown TERM' TERM
trap 'shutdown INT' INT

engine_healthy() (
  # Plain HTTP over bash's /dev/tcp: no curl/wget needed in the slim image.
  # Runs in a subshell so a refused connection can never abort the script.
  exec 2>/dev/null
  exec 3<>"/dev/tcp/127.0.0.1/${ENGINE_PORT}" || exit 1
  printf 'GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n' >&3
  IFS= read -r -t 2 status <&3 || exit 1
  [[ "$status" == *" 200"* ]]
)

log "starting engine-rs on 127.0.0.1:${ENGINE_PORT}"
engine-rs &
ENGINE_PID=$!

deadline=$((SECONDS + ENGINE_WAIT_SECS))
until engine_healthy; do
  if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
    wait "$ENGINE_PID" || true
    log "engine-rs exited before becoming healthy"
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    log "engine-rs not healthy after ${ENGINE_WAIT_SECS}s"
    kill -TERM "$ENGINE_PID" 2>/dev/null || true
    exit 1
  fi
  sleep 0.2
done
log "engine-rs healthy after ${SECONDS}s"

cd "$API_DIR"
log "starting uvicorn on 0.0.0.0:${PORT:-8000}"
uvicorn src.main:app --host 0.0.0.0 --port "${PORT:-8000}" \
  --proxy-headers --forwarded-allow-ips="*" &
API_PID=$!

# Block until either child exits (traps still fire during `wait`).
set +e
wait -n "$ENGINE_PID" "$API_PID"
status=$?
set -e
trap - TERM INT
if kill -0 "$API_PID" 2>/dev/null; then
  log "engine-rs exited (status ${status}); stopping uvicorn"
else
  log "uvicorn exited (status ${status}); stopping engine-rs"
fi
kill -TERM "$API_PID" "$ENGINE_PID" 2>/dev/null || true
wait 2>/dev/null || true
exit "$status"
