#!/bin/zsh
# Mac-side watcher for the full Goal 1 winner run (Colab T4 session esp_t4g, run g1_4x64_onereq_full).
# Every 15 min: colab_progress.py -> runs/g1full/progress.txt + watch.log; pulls every 20K-step checkpoint
# (405 MB each) so a lost session costs at most 20K steps; on ALL_DONE pulls last.pt, best.pt and the logs,
# then stops the session. Never requests a new GPU.
cd /path/to/ai-ml/esp32
S=esp_t4g; RUN=g1_4x64_onereq_full; D=runs/g1full; mkdir -p $D
get() { perl -e 'alarm 1200; exec @ARGV' colab download -s $S /content/esp32/$1 $2.part >/dev/null 2>&1 && mv $2.part $2; }
while true; do
  out=$(perl -e 'alarm 120; exec @ARGV' colab exec -s $S -f colab_progress.py 2>&1 | grep -viE "bearer|token")
  if echo "$out" | grep -qiE "appears to be lost|no active session|not found"; then echo "$(date +%T) session gone" >> $D/watch.log; exit 1; fi
  { echo "updated $(date '+%F %T')"; echo "$out"; } > $D/progress.txt
  echo "$(date +%T) $(echo "$out" | grep -E '^step |^setup' | head -1 | cut -c1-150)" >> $D/watch.log
  echo "$out" | grep '^ALERT' | while read -r l; do echo "$(date +%T) $l" >> $D/watch.log; done
  echo "$out" | grep -E '^CKPT ckpt_0[0-9]*[02468]0000\.pt' | while read -r _ name size mt; do
    [ -f $D/$name ] && [ "$(stat -f %z $D/$name)" = "$size" ] && continue
    get runs/$RUN/$name $D/$name
    if [ "$(stat -f %z $D/$name 2>/dev/null)" = "$size" ]; then echo "$(date +%T) pulled $name" >> $D/watch.log; else rm -f $D/$name; echo "$(date +%T) pull of $name failed, retry next check" >> $D/watch.log; fi
  done
  if echo "$out" | grep -qE "ALL_DONE|TRAIN_EXITED"; then
    for f in last.pt best.pt log.txt; do get runs/$RUN/$f $D/$f; done
    get runs/$RUN.out $D/$RUN.out; get setup.log $D/setup.log
    ls -l $D >> $D/watch.log
    if echo "$out" | grep -q ALL_DONE; then
      colab stop -s $S >> $D/watch.log 2>&1; echo "$(date +%T) FINAL pulled, session stopped" >> $D/watch.log; exit 0
    fi
    echo "$(date +%T) TRAIN_EXITED: files pulled, session kept for a fix" >> $D/watch.log; exit 2
  fi
  sleep 900
done
