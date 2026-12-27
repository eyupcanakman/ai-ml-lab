#!/bin/zsh
# Bring up one Colab G4 session and start a self-banking screen queue.
#   ./kaggle/g4_up.sh <queue-letter> [gpu]      (gpu default g4)
# Layout on the VM (what g4_queue.py's BASE expects):
#   /content/c2/build_token_model.py   <- <private-dataset> (trainer channel)
#   /content/c3/tok32000_*             <- <private-dataset> (data)
# Logs + ckpts bank to Kaggle <private-dataset> after every run.
set -e
Q=$1; GPU=${2:-g4}; S=$3
cd "$(dirname "$0")/.."
if [ -z "$S" ]; then
OUT=$(colab new --gpu $GPU 2>&1 | tail -3)
echo "$OUT"
S=$(echo "$OUT" | grep -o "session '[0-9a-f]*'" | tr -d "'" | awk '{print $2}')
# Record the id IMMEDIATELY, before anything below can fail. `set -e` means
# any later error aborts this script while the session keeps running and
# billing; if the id were only logged at the end (as it was until
# 2026-08-30) that session would be unreachable and invisible -- a ghost we
# made ourselves.
[ -n "$S" ] && echo "$S" >> kaggle/sessions.log
fi
[ -n "$S" ] || { echo "no session id"; exit 1; }
echo "session $S queue $Q"
colab upload ~/.kaggle/access_token /root/.kaggle/access_token -s $S >/dev/null 2>&1 || \
  { echo "import os; os.makedirs('/root/.kaggle', exist_ok=True)" | colab exec -s $S >/dev/null; \
    colab upload ~/.kaggle/access_token /root/.kaggle/access_token -s $S | tail -1; }
colab upload kaggle/g4_queue.py /content/g4_queue.py -s $S | tail -1
colab upload fetch_ds.py /content/fetch_ds.py -s $S | tail -1
# extra data per queue family: SHUF* = document-shuffled corpus3 (2k-window
# fix test, 2026-10-07), C4* = corpus4 (the long run)
EXTRA=""
# the code channel comes file by file too: a freshly pushed version lists
# its files before its zip exists, and the whole-dataset download 404s in
# that window (killed all three sessions of the 2026-10-08 batch at setup).
# corpus3 + embbank only for the older queue families that read them.
LEGACY="kaggle datasets download -d KAGGLE_USER/<private-dataset-12> -p /content/c3 --unzip && kaggle datasets download -d KAGGLE_USER/<private-dataset-13> -p /content/emb --unzip; "
case "$Q" in
  C4*|C5*|C6*|SP5*|BB5*|PROBE*) LEGACY="" ;;
esac
case "$Q" in
  # file by file (fetch_ds.py): the whole-dataset endpoint 404s on multi-GB
  # datasets, and that silently idled 67 sessions on 2026-10-07
  *SHUF*) EXTRA="python /content/fetch_ds.py KAGGLE_USER/<private-dataset-14> /content/c3s && " ;;
  C4*)    EXTRA="python /content/fetch_ds.py KAGGLE_USER/<private-dataset-15> /content/c4 && " ;;
  # corpus5 + the finished long model's weights (init_long512.pt)
  # C6*: corpus6-settings screens, still trained on corpus5 (2026-10-12: the
  # first C6 launch matched no case, fetched no data and crashed at step 0)
  # the corpus6 run and its cooldown branch: corpus6 itself (2026-10-13);
  # listed BEFORE C6*, the first matching pattern wins
  C6_MAIN*|C6_COOL*) EXTRA="python /content/fetch_ds.py KAGGLE_USER/<private-dataset-16> /content/c6 && " ;;
  C5*|C6*) EXTRA="python /content/fetch_ds.py KAGGLE_USER/<private-dataset-9> /content/c5 && " ;;
  # speed probes: a 60M-token corpus5 slice at the same paths
  SP5*)   EXTRA="python /content/fetch_ds.py KAGGLE_USER/<private-dataset-17> /content/c5 && " ;;
  # byte model: the 1B-byte corpus5 sample (build_bytes5.py)
  BB5*)   EXTRA="python /content/fetch_ds.py KAGGLE_USER/<private-dataset-18> /content/bb5 && " ;;
esac
# setup + queue as ONE detached chain (never long work inside colab exec)
cat <<EOF | colab exec -s $S | tail -2
import subprocess, os
os.chmod('/root/.kaggle/access_token', 0o600)
chain = ("pip -q install kaggle liger-kernel >/dev/null 2>&1; "
    "python /content/fetch_ds.py KAGGLE_USER/<private-dataset-19> /content/c2 && "
    "${LEGACY}"
    "{ ${EXTRA}echo SETUP_OK; } || { echo QUEUE_ABORT setup-failed; "
    "echo QUEUE_ABORT setup > /content/queue.done; exit 1; }; "
    "python /content/g4_queue.py $Q")
p = subprocess.Popen(["bash", "-c", chain], stdout=open("/content/queue.log", "w"),
                     stderr=subprocess.STDOUT)
print("CHAIN_STARTED", p.pid)
EOF
# (the id was already logged right after `colab new`, above)
