#!/bin/bash
# Bank Adam eps fix test: design4m flags + --bank-eps 1e-20, 1,000 steps from scratch on
# the original data (tokens 0..3B, same seed => same batches as design4m).
cd /content/te7
rm -f /content/fw/READY /content/fw/tokens_train.npy
echo "$(date +%T) eps_test: data reset to tokens 0..3B" >> done7.txt
TE7_MAXJOBS=1 python3 runjobs7.py > runner7.out 2>&1
