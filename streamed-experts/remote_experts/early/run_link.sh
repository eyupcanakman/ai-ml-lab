#!/bin/zsh
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4
run() { nice -n 10 .venv/bin/python remote_experts/client.py --port 8089 "$@" 2>&1 | grep -v -E "Warning|Loading weights|warn"; }
run --fmt int4 --cache 768 --tokens 32
run --fmt int4 --cache 384 --tokens 32
run --fmt int4 --cache 192 --tokens 32
run --fmt int4 --cache 192 --tokens 32 --prefetch 8
run --fmt int4 --cache 96 --tokens 32
run --fmt bf16 --cache 768 --tokens 32
run --fmt bf16 --cache 192 --tokens 16
echo ALL_DONE
