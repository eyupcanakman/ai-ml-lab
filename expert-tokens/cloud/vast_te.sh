#!/bin/zsh
# vast.ai lane for the expert-token model (te_train.py), 2026-12-02.
# Colab GPUs have been unassignable since ~2026-11-22 (HTTP 503 on assign).
#
#   ./kaggle/vast_te.sh <offer_id> <$/h> <jobfile> [name]
#
# jobfile: one te_train.py argument line per stack (no --device/--data/
# --out; this script adds them). Stacks run one after another on the box.
# Logs + checkpoints come back to results/te/<name>/ after EVERY stack, so
# a box death loses at most the stack in progress.
#
# CREDENTIAL RULE (standing): nothing secret reaches a rented box.
#   data    -> built on the box from Hugging Face (te_prep.py, anonymous)
#   code    -> scp'd from here
#   results -> scp'd back here
set -u
OFFER=$1; PRICE=$2; JOBS=$3; NAME=${4:-$(date +%m%d_%H%M)}
V=(uvx --from vastai vastai)
IMG="vastai/pytorch"
cd "$(dirname "$0")/.."
OUTD=results/te/$NAME
mkdir -p $OUTD
LOG=$OUTD/vast.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a $LOG }

say "offer $OFFER at \$$PRICE/h, jobs from $JOBS ($(grep -c . $JOBS) stacks)"
OUT=$($V create instance $OFFER --image $IMG --disk 30 --ssh --direct --raw)
IID=$(echo "$OUT" | python3 -c "import json,sys; print(json.load(sys.stdin).get('new_contract',''))")
if ! echo "$OUT" | python3 -c "import json,sys; sys.exit(0 if json.load(sys.stdin).get('success') else 1)"; then
  say "create failed: $(echo "$OUT" | grep -v instance_api_key)"
  [ -n "$IID" ] && echo y | $V destroy instance $IID >/dev/null 2>&1
  exit 1
fi
say "instance $IID"
echo $IID > $OUTD/instance_id
trap 'echo y | $V destroy instance $IID >/dev/null 2>&1; say "instance $IID DESTROYED"' EXIT

VHOST=""; VPORT=""
for i in {1..90}; do
  ST=$($V show instance $IID --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('actual_status'), d.get('ssh_host'), d.get('ssh_port'))")
  set -- ${=ST}
  [ "$1" = "running" ] && [ "$2" != "None" ] && { VHOST=$2; VPORT=$3; break; }
  sleep 10
done
[ -n "$VHOST" ] || { say "instance never came up"; exit 1; }
SSH=(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $VPORT root@$VHOST)
for i in {1..36}; do $SSH echo SSH_OK 2>/dev/null | grep -q SSH_OK && break; sleep 10; done
$SSH echo SSH_OK 2>/dev/null | grep -q SSH_OK || { say "ssh never came up"; exit 1; }
say "ssh up"

$SSH "mkdir -p /root/te"
scp -q -o StrictHostKeyChecking=no -P $VPORT te_model.py te_train.py te_prep.py test_te.py root@$VHOST:/root/te/
PY=$($SSH 'for c in /venv/main/bin/python /opt/conda/bin/python /usr/bin/python3 python3; do "$c" -c "import torch, numpy" >/dev/null 2>&1 && { echo "$c"; break; }; done' | tr -d "\r" | tail -1)
[ -n "$PY" ] || { say "no torch python on box"; exit 1; }
$SSH "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; \
      $PY -c 'import torch;print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available())'" 2>&1 \
  | grep -v "Welcome to vast\|Have fun" | tee -a $LOG
say "tests on the box (CPU)"
$SSH "cd /root/te && $PY test_te.py 2>&1 | tail -3" 2>&1 | grep -v "Welcome\|Have fun" | tee -a $LOG
$SSH "cd /root/te && $PY test_te.py 2>&1 | grep -q 'ALL TESTS PASSED'" || { say "TESTS FAILED on box"; exit 1; }
say "data from Hugging Face"
$SSH "cd /root/te && $PY te_prep.py --out /root/te/data 2>&1 | tail -2" 2>&1 | grep -v "Welcome\|Have fun" | tee -a $LOG

i=0
while IFS= read -r ARGS; do
  [ -z "$ARGS" ] && continue
  i=$((i+1))
  TAG=$(echo "$ARGS" | sed -E 's/.*--tag ([^ ]+).*/\1/')
  say "stack $i: $TAG"
  $SSH "cd /root/te && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY te_train.py $ARGS --device cuda --data /root/te/data \
        --out /root/te/$TAG.pt > /root/te/$TAG.log 2>&1; tail -4 /root/te/$TAG.log" < /dev/null 2>&1 \
    | grep -v "Welcome\|Have fun" | tee -a $LOG
  scp -q -o StrictHostKeyChecking=no -P $VPORT root@$VHOST:/root/te/$TAG.log $OUTD/ < /dev/null
  scp -q -o StrictHostKeyChecking=no -P $VPORT root@$VHOST:/root/te/$TAG.pt $OUTD/ < /dev/null 2>/dev/null
  grep -q "^steady" $OUTD/$TAG.log 2>/dev/null && say "  $TAG done, pulled" || say "  $TAG FAILED (log pulled)"
done < $JOBS
say "ALL STACKS FINISHED"
