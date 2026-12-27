#!/bin/zsh
# detached: survives a closed terminal
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
LOG=/tmp/remote_moe/pipeline.log
f() { grep -v -E "Warning|Loading weights|warn"; }
echo "dry run start $(date)" >> $LOG
nice -n 10 .venv/bin/python remote_experts/traces.py --device cpu --wins 2 --win 128 --chars 6000 --batch 2 \
  --out /tmp/remote_moe/dry_summary.json --trace-out /tmp/remote_moe/dry_traces.npz 2>&1 | f > /tmp/remote_moe/dry.log
if ! grep -q "^saved" /tmp/remote_moe/dry.log; then echo "PIPELINE_FAILED dry run $(date)" >> $LOG; exit 1; fi
echo "traces start $(date)" >> $LOG
nice -n 10 .venv/bin/python remote_experts/traces.py 2>&1 | f > /tmp/remote_moe/traces.log
if ! grep -q "^saved" /tmp/remote_moe/traces.log; then echo "PIPELINE_FAILED traces $(date)" >> $LOG; exit 1; fi
echo "link runs start $(date)" >> $LOG
run() { nice -n 10 .venv/bin/python remote_experts/client.py --port 8089 "$@" 2>&1 | f >> /tmp/remote_moe/run_link.log; }
run --fmt int4 --cache 96 --tokens 32
run --fmt bf16 --cache 768 --tokens 32
run --fmt bf16 --cache 192 --tokens 16
echo "replay start $(date)" >> $LOG
python3 remote_experts/replay.py --compute-s 0.11 > /tmp/remote_moe/replay.log 2>&1
python3 remote_experts/replay.py --compute-s 0.11 --k 4 --out results/remote_experts/replay_k4.json > /tmp/remote_moe/replay_k4.log 2>&1
echo "PIPELINE_DONE $(date)" >> $LOG
