#!/usr/bin/env bash
# Rehearsal on the 1211 recordings with a fake ssh (no phone, no arm host, nothing is sent anywhere).
#   rehearsal/run.sh full|stop|crash|t1down [screenshot-dir]
# SAFETY_MONITOR_PYTHON: Python with requirements.txt installed (default python3).
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${SAFETY_MONITOR_PYTHON:-python3}"
PORT="${SAFETY_MONITOR_PORT:-8720}"
CONFIG="${SAFETY_MONITOR_CONFIG:-rehearsal/config.rehearsal.json}"
export FAKE_ROBOT_DIR="${FAKE_ROBOT_DIR:-/tmp/safety-monitor-rehearsal}"
export FAKE_T4_S="${FAKE_T4_S:-12}" FAKE_T5_S="${FAKE_T5_S:-20}"
if ! mkdir -p "$FAKE_ROBOT_DIR"; then exit 1; fi
"$PY" app.py --mode rehearse --config "$CONFIG" --scenario --python "$PY" --port "$PORT" &
app=$!
trap 'kill -INT $app 2>/dev/null; wait $app 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do
  kill -0 "$app" 2>/dev/null || exit 1
  "$PY" -c 'import socket,sys; socket.create_connection(("127.0.0.1", int(sys.argv[1])), 1)' "$PORT" 2>/dev/null && break
  sleep 0.2
done
"$PY" rehearsal/drive.py --scenario "$1" --port "$PORT" ${2:+--shots "$2"}
