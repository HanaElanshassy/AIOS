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
mkdir -p "$SCRATCH" "$DATA_DIR"

if [ "$(id -u)" -eq 0 ]; then
  echo "Do not run as root." >&2
  exit 1
fi

# Sync probe is intentionally OFF for all train/val/test captures.
run_one() {
  local run_id="$1" split="$2" cat="$3" label="$4" dur="$5" mode="$6" cycles="$7" burst="$8" gap="$9" seed="${10}"
  local db="$DATA_DIR/${split}_${run_id}.sqlite3"
  if [ -f "$db" ]; then
    echo "=== Skipping existing $db ==="
    return
  fi

  echo "=== [$split/$run_id] Cooldown 45s ==="
  sync
  sleep 45

  "$PY" "$REPO_ROOT/io_work/scripts/capture_run.py" \
    --run-id "${split}_${run_id}" --out-db "$db" --category "$cat" --workload-label "$label" \
    --split-tag "$split" --scratch-dir "$SCRATCH" --duration "$dur" &
  local cap_pid=$!

  trap 'kill -TERM "$cap_pid" 2>/dev/null || true' INT TERM

  "$PY" "$REPO_ROOT/io_work/scripts/workloads.py" \
    --mode "$mode" --scratch-dir "$SCRATCH" --lead-in 60 \
    --cycles "$cycles" --burst-s "$burst" --gap-s "$gap" --seed "$seed" || true

  wait "$cap_pid" 2>/dev/null || true
  trap - INT TERM
  echo "=== [$split/$run_id] Done ==="
}

if [ "$PHASE" = "trainval" ]; then
  # ~10.5 hours total: ~8h train + ~2.5h val (sync probe OFF)
  run_one tv01 train quiet          quiet_long_1       2400 quiet          1 2280 0   101
  run_one tv02 train confounder     cpu_ram_1          1800 confounder     3 360  180 102
  run_one tv03 train ramp           buf_ramp_a         2400 ramp           8 100  160 103
  run_one tv04 train ramp           buf_ramp_b         2400 ramp           8 110  150 104
  run_one tv05 train stepped_direct step_direct_a      2400 stepped_direct 8 100  160 105
  run_one tv06 train stepped_direct step_direct_b      2400 stepped_direct 8 90   170 106
  run_one tv07 train spike          spike_a            2100 spike          8 60   160 107
  run_one tv08 train mixed          mixed_a            2400 mixed          8 100  160 108
  run_one tv09 train quiet          quiet_long_2       2400 quiet          1 2280 0   109
  run_one tv10 train confounder     cpu_ram_2          1800 confounder     3 360  180 110
  run_one tv11 train ramp           buf_ramp_c         2400 ramp           8 95   165 111
  run_one tv12 train mixed          mixed_b            2400 mixed          8 105  155 112

  # Validation runs (~3 hours)
  run_one v01  val   quiet          val_quiet          2400 quiet          1 2280 0   201
  run_one v02  val   confounder     val_confounder     1800 confounder     3 360  180 202
  run_one v03  val   ramp           val_ramp           2100 ramp           7 100  160 203
  run_one v04  val   stepped_direct val_stepped        2100 stepped_direct 7 100  160 204
  run_one v05  val   spike          val_spike          1500 spike          6 55   150 205
  run_one v06  val   mixed          val_mixed          1800 mixed          6 100  160 206
else
  # Dedicated ~5.3-hour held-out Test block:
  # ~2.5h pure quiet + confounder + ~1.7h inter-burst gaps (~4.2h non-event) + ~45-50 stress bursts
  run_one te01 test  quiet          test_quiet_1       3600 quiet          1 3480 0   301
  run_one te02 test  confounder     test_confounder_1  2400 confounder     4 360  180 302
  run_one te03 test  ramp           test_ramp_1        2700 ramp           10 90  150 303
  run_one te04 test  stepped_direct test_stepped_1     2700 stepped_direct 10 90  150 304
  run_one te05 test  spike          test_spike_1       2100 spike          10 50  130 305
  run_one te06 test  mixed          test_mixed_1       2700 mixed          10 95  145 306
  run_one te07 test  quiet          test_quiet_2       2400 quiet          1 2280 0   307
  run_one te08 test  confounder     test_confounder_2  1200 confounder     2 360  180 308
fi
