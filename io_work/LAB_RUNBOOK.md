# AIOS Disk I/O Predictor - University Lab Runbook

Run all commands as a normal non-root user on Ubuntu 26.10 (no sudo for capture/workloads). Disable auto-sleep before long captures.

## 1. Clone & Setup (~3 min)

    git clone -b feat/io-predictor [https://github.com/HanaElanshassy/AIOS.git](https://github.com/HanaElanshassy/AIOS.git) ~/AIOS
    cd ~/AIOS
    # Optional if sudo is available and fio/stress-ng are missing:
    # sudo apt update && sudo apt install -y fio stress-ng python3-venv
    ./io_work/scripts/setup_lab.sh

## 2. Run 5 Pilot Captures (~35 min, sync probe ON)

    cd ~/AIOS
    ./io_work/scripts/run_pilots.sh

## 3. Run Main Capture Campaign (sync probe OFF)

    cd ~/AIOS
    ./io_work/scripts/run_campaign.sh trainval
    ./io_work/scripts/run_campaign.sh test

## 4. Train, Evaluate (H1), and Benchmark Overhead (NFR3) (~5 min)

    cd ~/AIOS
    source .venv_io/bin/activate
    python io_work/src/train_eval.py --data-dir io_work/data --out-dir io_work/artifacts
    python io_work/scripts/benchmark_overhead.py --artifact io_work/artifacts/io_model.joblib --data-dir io_work/data

## 5. Files to Send Back
- io_work/logs/host_prereqs.txt
- io_work/logs/pilot_report.txt
- io_work/artifacts/results.json
- io_work/artifacts/io_model.joblib
- Terminal output of benchmark_overhead.py
