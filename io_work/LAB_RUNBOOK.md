# AIOS Disk I/O Predictor - University Lab Runbook

Run all commands as a normal non-root user on Ubuntu 26.10 (no sudo for capture/workloads). Disable auto-sleep before long captures.

## 1. Clone & Setup (~3 min)

    git clone -b feat/io-predictor https://github.com/HanaElanshassy/AIOS.git ~/AIOS
    cd ~/AIOS
    # Optional if sudo is available and fio/stress-ng are missing:
    # sudo apt update && sudo apt install -y fio stress-ng python3-venv
    ./io_work/scripts/setup_lab.sh

## 2. Run 5 Pilot Captures (~35 min, sync probe ON)

    cd ~/AIOS
    ./io_work/scripts/run_pilots.sh

Send io_work/logs/host_prereqs.txt and io_work/logs/pilot_report.txt to Hana before Step 3.

## 3. Run Main Capture Campaign (sync probe OFF, 30-min checkpoints)

Every run is 30 minutes and saves atomically. After each 30-min block, io_work/aios_io_handoff.tar.gz and io_work/logs/campaign_progress.txt are updated automatically. If interrupted at any point, re-run the same command to resume safely from the last completed 30-min block:

    cd ~/AIOS
    ./io_work/scripts/run_campaign.sh trainval
    ./io_work/scripts/run_campaign.sh test

## 4. Train, Evaluate (H1), Benchmark Overhead (NFR3), and Package All Data (~5 min)

    cd ~/AIOS
    source .venv_io/bin/activate
    python io_work/src/train_eval.py --data-dir io_work/data --out-dir io_work/artifacts
    python io_work/scripts/benchmark_overhead.py --artifact io_work/artifacts/io_model.joblib --data-dir io_work/data | tee io_work/artifacts/benchmark_overhead.json
    tar -czf io_work/aios_io_handoff.tar.gz --exclude='*.part' io_work/data io_work/logs io_work/artifacts

## 5. File to Send Back to Hana
Send the single archive file io_work/aios_io_handoff.tar.gz (contains all raw SQLite datasets, logs, trained model, results.json, and benchmark_overhead.json).
