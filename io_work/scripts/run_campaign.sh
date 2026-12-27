#!/usr/bin/env bash
set -euo pipefail

PHASE="${1:-}"
if [[ "$PHASE" != "trainval" && "$PHASE" != "test" ]]; then
  echo "Usage: $0 <trainval|test>" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON_BIN:-$REPO_ROOT/.venv_io/bin/python}"
[ -x "$PY" ] || PY="python3"
SCRATCH="${SCRATCH_DIR:-$HOME/aios_bench}"
DATA_DIR="$REPO_ROOT/io_work/data"
LOG_DIR="$REPO_ROOT/io_work/logs"
ART_DIR="$REPO_ROOT/io_work/artifacts"
HANDOFF="$REPO_ROOT/io_work/aios_io_handoff.tar.gz"
PROGRESS="$LOG_DIR/campaign_progress.txt"
mkdir -p "$SCRATCH" "$DATA_DIR" "$LOG_DIR" "$ART_DIR"

if [ "$(id -u)" -eq 0 ]; then
  echo "Do not run as root." >&2
  exit 1
fi

update_checkpoint() {
  local last_id="$1"
  local done_count
  done_count=$(find "$DATA_DIR" -maxdepth 1 -name '*.sqlite3' | wc -l | tr -d ' ')
  printf '%s | completed=%s | last=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$done_count" "$last_id" | tee -a "$PROGRESS"
  tar -czf "${HANDOFF}.tmp" --exclude='*.part' -C "$REPO_ROOT" io_work/data io_work/logs io_work/artifacts
  mv "${HANDOFF}.tmp" "$HANDOFF"
  echo "=== Checkpoint updated: $HANDOFF ($done_count runs saved) ==="
}

INTERRUPTED=0

# Sync probe is OFF for all train/val/test captures.
# Every run is strictly 30 minutes (1800s) so checkpoints flush every ~30 min between runs.
run_one() {
  local run_id="$1" split="$2" cat="$3" label="$4" dur="$5" mode="$6" cycles="$7" burst="$8" gap="$9" seed="${10}"
  local db="$DATA_DIR/${split}_${run_id}.sqlite3"
  local part_db="${db}.part"
  if [ -f "$db" ]; then
    echo "=== Skipping completed $db ==="
    return
  fi
  rm -f "$part_db"

  echo "=== [$split/$run_id] Cooldown 45s ==="
  sync
  sleep 45

  INTERRUPTED=0
  "$PY" "$REPO_ROOT/io_work/scripts/capture_run.py" \
    --run-id "${split}_${run_id}" --out-db "$part_db" --category "$cat" --workload-label "$label" \
    --split-tag "$split" --scratch-dir "$SCRATCH" --duration "$dur" &
  local cap_pid=$!

  trap 'INTERRUPTED=1; kill -TERM "$cap_pid" 2>/dev/null || true' INT TERM

  "$PY" "$REPO_ROOT/io_work/scripts/workloads.py" \
    --mode "$mode" --scratch-dir "$SCRATCH" --lead-in 60 \
    --cycles "$cycles" --burst-s "$burst" --gap-s "$gap" --seed "$seed" || true

  local cap_rc=0
  wait "$cap_pid" || cap_rc=$?
  trap - INT TERM

  if [ "$INTERRUPTED" -ne 0 ] || [ "$cap_rc" -ne 0 ] || [ ! -f "$part_db" ]; then
    rm -f "$part_db"
    echo "=== [$split/$run_id] Interrupted; discarded partial run. Re-run to resume from last 30-min checkpoint. ===" >&2
    exit 130
  fi

  mv "$part_db" "$db"
  update_checkpoint "${split}_${run_id}"
}

if [ "$PHASE" = "trainval" ]; then
  # Train: 16 x 30-min runs (8.0h), checkpoint updated after every 30-min run
  run_one tv01 train quiet          quiet_1            1800 quiet          1 1680 0   101
  run_one tv02 train confounder     cpu_ram_1          1800 confounder     3 360  180 102
  run_one tv03 train ramp           buf_ramp_a         1800 ramp           6 100  160 103
  run_one tv04 train ramp           buf_ramp_b         1800 ramp           6 110  150 104
  run_one tv05 train stepped_direct step_direct_a      1800 stepped_direct 6 100  160 105
  run_one tv06 train stepped_direct step_direct_b      1800 stepped_direct 6 90   170 106
  run_one tv07 train spike          spike_a            1800 spike          7 60   160 107
  run_one tv08 train mixed          mixed_a            1800 mixed          6 100  160 108
  run_one tv09 train quiet          quiet_2            1800 quiet          1 1680 0   109
  run_one tv10 train confounder     cpu_ram_2          1800 confounder     3 360  180 110
  run_one tv11 train ramp           buf_ramp_c         1800 ramp           6 95   165 111
  run_one tv12 train stepped_direct step_direct_c      1800 stepped_direct 6 95   165 112
  run_one tv13 train spike          spike_b            1800 spike          7 55   165 113
  run_one tv14 train mixed          mixed_b            1800 mixed          6 105  155 114
  run_one tv15 train quiet          quiet_3            1800 quiet          1 1680 0   115
  run_one tv16 train ramp           buf_ramp_d         1800 ramp           6 100  160 116

  # Val: 6 x 30-min runs (3.0h)
  run_one v01  val   quiet          val_quiet          1800 quiet          1 1680 0   201
  run_one v02  val   confounder     val_confounder     1800 confounder     3 360  180 202
  run_one v03  val   ramp           val_ramp           1800 ramp           6 100  160 203
  run_one v04  val   stepped_direct val_stepped        1800 stepped_direct 6 100  160 204
  run_one v05  val   spike          val_spike          1800 spike          7 55   150 205
  run_one v06  val   mixed          val_mixed          1800 mixed          6 100  160 206
else
  # Held-out Test: 11 x 30-min runs (5.5h, ~4.2h non-event + 40+ stress bursts)
  run_one te01 test  quiet          test_quiet_1       1800 quiet          1 1680 0   301
  run_one te02 test  confounder     test_confounder_1  1800 confounder     3 360  180 302
  run_one te03 test  ramp           test_ramp_1        1800 ramp           7 90   140 303
  run_one te04 test  stepped_direct test_stepped_1     1800 stepped_direct 7 90   140 304
  run_one te05 test  spike          test_spike_1       1800 spike          8 50   130 305
  run_one te06 test  mixed          test_mixed_1       1800 mixed          7 95   135 306
  run_one te07 test  quiet          test_quiet_2       1800 quiet          1 1680 0   307
  run_one te08 test  confounder     test_confounder_2  1800 confounder     3 360  180 308
  run_one te09 test  ramp           test_ramp_2        1800 ramp           7 90   140 309
  run_one te10 test  stepped_direct test_stepped_2     1800 stepped_direct 7 90   140 310
  run_one te11 test  quiet          test_quiet_3       1800 quiet          1 1680 0   311
fi
