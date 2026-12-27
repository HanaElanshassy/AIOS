#!/usr/bin/env bash
set -euo pipefail

SCRATCH_DIR="${1:-$HOME/aios_bench}"
mkdir -p "$SCRATCH_DIR"
PART_SRC=$(findmnt -no SOURCE "$SCRATCH_DIR")
WHOLE_DEV=$(lsblk -no PKNAME "$PART_SRC" 2>/dev/null | head -n 1)
[ -z "$WHOLE_DEV" ] && WHOLE_DEV=$(basename "$PART_SRC")

{
  echo "=== OS & KERNEL ==="
  grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release || true
  uname -r
  echo "=== USER & SUDO CHECK ==="
  echo "UID=$(id -u) USER=$(whoami)"
  sudo -n true 2>/dev/null && echo "SUDO=passwordless" || echo "SUDO=prompt_or_unavailable"
  echo "=== CPU & RAM ==="
  nproc
  free -h
  echo "=== PSI (/proc/pressure/io) ==="
  cat /proc/pressure/io 2>&1 || true
  echo "=== CGROUP V2 ==="
  stat -fc %T /sys/fs/cgroup || true
  cat /sys/fs/cgroup/cgroup.controllers 2>&1 || true
  echo "=== TARGET DISK & SCHEDULER ==="
  echo "SCRATCH_DIR=$SCRATCH_DIR"
  echo "MOUNT_SOURCE=$PART_SRC"
  echo "WHOLE_DEV=$WHOLE_DEV"
  lsblk -d -o NAME,TYPE,ROTA,SIZE,TRAN
  cat "/sys/block/$WHOLE_DEV/queue/scheduler" 2>&1 || true
  echo "=== DISKSTATS LINE ==="
  awk -v d="$WHOLE_DEV" '$3 == d {print}' /proc/diskstats || true
  echo "=== FREE SPACE (SCRATCH & /dev/shm) ==="
  df -h "$SCRATCH_DIR" /dev/shm
  echo "=== NON-ROOT /proc/self/io ==="
  cat /proc/self/io 2>&1 || true
  echo "=== TOOLS ==="
  for cmd in python3 sqlite3 fio stress-ng git; do
    command -v "$cmd" >/dev/null && echo "$cmd: $(command -v "$cmd")" || echo "$cmd: MISSING"
  done
} | tee "$HOME/AIOS/io_work/logs/host_prereqs.txt"
