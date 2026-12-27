#!/bin/zsh
# Logs the Kaggle kernel status every 30 min; downloads the output once it is no longer queued/running.
cd /path/to/ai-ml/esp32
K=eyupcanakman/esp32-multipass; D=runs/kaggle_multipass
while true; do
  s=$(../.venv/bin/kaggle kernels status $K 2>&1 | grep -v Warning)
  echo "$(date '+%F %T') $s" >> $D/watch.log
  if ! echo "$s" | grep -qE "RUNNING|QUEUED"; then
    ../.venv/bin/kaggle kernels output $K -p $D >> $D/watch.log 2>&1
    echo "$(date '+%F %T') output pulled" >> $D/watch.log; exit 0
  fi
  sleep 1800
done
