#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON_BIN:-$REPO_ROOT/.venv_io/bin/python}"
[ -x "$PY" ] || PY="python3"
SCRATCH="${SCRATCH_DIR:-$HOME/aios_bench}"
DATA_DIR="$REPO_ROOT/io_work/data"
LOG_DIR="$REPO_ROOT/io_work/logs"
mkdir -p "$SCRATCH" "$DATA_DIR" "$LOG_DIR"

if [ "$(id -u)" -eq 0 ]; then
  echo "Do not run as root." >&2
  exit 1
fi

run_one() {
  local run_id="$1" cat="$2" label="$3" dur="$4" mode="$5" cycles="$6" burst="$7" gap="$8"
  local db="$DATA_DIR/${run_id}.sqlite3"
  local probe_jsonl="/dev/shm/aios_probe_${run_id}_$$.jsonl"
  [ -w /dev/shm ] || probe_jsonl="$DATA_DIR/${run_id}_probe.jsonl"

  echo "=== [$run_id] Syncing & 30s cooldown ==="
  sync
  sleep 30

  "$PY" "$REPO_ROOT/io_work/scripts/capture_run.py" \
    --run-id "$run_id" --out-db "$db" --category "$cat" --workload-label "$label" \
    --split-tag pilot --scratch-dir "$SCRATCH" --duration "$dur" \
    --probe-jsonl "$probe_jsonl" &
  local cap_pid=$!

  "$PY" "$REPO_ROOT/io_work/scripts/sync_probe.py" \
    --scratch-dir "$SCRATCH" --out-jsonl "$probe_jsonl" \
    --interval 1.5 --duration "$dur" &
  local prb_pid=$!

  trap 'kill -TERM "$prb_pid" "$cap_pid" 2>/dev/null || true' INT TERM

  "$PY" "$REPO_ROOT/io_work/scripts/workloads.py" \
    --mode "$mode" --scratch-dir "$SCRATCH" --lead-in 60 \
    --cycles "$cycles" --burst-s "$burst" --gap-s "$gap" || true

  wait "$prb_pid" 2>/dev/null || true
  wait "$cap_pid" 2>/dev/null || true
  trap - INT TERM
  echo "=== [$run_id] Saved to $db ==="
}

# 5 pilot runs (~35 min total), all with sync probe ON at identical 1.5s cadence
run_one pilot_01_quiet      quiet          quiet_baseline   360 quiet          1 240 0
run_one pilot_02_confounder confounder     cpu_ram_only     360 confounder     1 180 0
run_one pilot_03_ramp       ramp           buffered_ramp_2x 420 ramp           2 90  75
run_one pilot_04_stepped    stepped_direct stepped_4k_2x    420 stepped_direct 2 90  75
run_one pilot_05_spike      spike          abrupt_spike_3x  420 spike          3 55  60

"$PY" "$REPO_ROOT/io_work/scripts/analyze_pilots.py" \
  --data-dir "$DATA_DIR" --glob "pilot_*.sqlite3" \
  | tee "$LOG_DIR/pilot_report.txt"
