#!/usr/bin/env bash
set -euo pipefail
if [ "$(id -u)" -eq 0 ]; then
  echo "Do not run as root." >&2
  exit 1
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
./io_work/scripts/check_prereqs.sh
python3 -m venv .venv_io
source .venv_io/bin/activate
pip install --upgrade pip
pip install -r io_work/requirements_io.txt
python -m unittest discover -s tests -p "test_gp1_demo.py" -v
python -m unittest discover -s io_work/tests -p "test_*.py" -v
echo "Setup complete! Next step: ./io_work/scripts/run_pilots.sh"
