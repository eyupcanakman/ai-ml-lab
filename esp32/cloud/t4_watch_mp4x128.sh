#!/bin/zsh
# Mac-side watcher for the expert-model run on the Colab T4 (session esp_t4c).
# Every 2 min: runs colab_progress.py on the VM, writes runs/colab_experts/progress.txt,
# notifies (macOS notification + alerts.log) when a new ALERT appears, and downloads every new or
# changed checkpoint (ckpt_<iter>.pt, best.pt) to runs/colab_experts/ckpts/ so a lost session or a
# bad stretch of training never costs more than one eval interval. The watched run is named in
# runs/colab_experts/current_run (VM: /content/esp32/current_run.txt). On ALL_DONE it pulls the final
# files, then keeps the session alive up to 3 h for a continuation run; touching
# runs/colab_experts/release stops the session. Never requests a new GPU.
cd /path/to/ai-ml/esp32
S=esp_t4d; D=runs/colab_experts; C=$D/ckpts; n=0; lastalert=""
RUN=$(cat $D/current_run 2>/dev/null || echo experts65k)
mkdir -p $C
notify() { osascript -e "display notification \"$1\" with title \"ESP32 expert run\"" >/dev/null 2>&1; }
pull() {
  for f in setup.log runs/$RUN.out runs/$RUN/log.txt data/md5.txt; do
    perl -e 'alarm 120; exec @ARGV' colab download -s $S /content/esp32/$f $D/${f//\//_} >/dev/null 2>&1
  done
}
while true; do
  out=$(perl -e 'alarm 90; exec @ARGV' colab exec -s $S -f colab_progress.py 2>&1 | grep -viE "bearer|token")
  { echo "updated $(date '+%F %T')"; echo "$out"; } > $D/progress.txt
  echo "$(date +%T) $(echo "$out" | grep -E '^step ' | head -1)" >> $D/watch.log
  n=$((n+1))
  alerts=$(echo "$out" | grep '^ALERT' | sort)
  if [ -n "$alerts" ] && [ "$alerts" != "$lastalert" ]; then
    echo "$(date '+%F %T')\n$alerts" >> $D/alerts.log
    notify "$(echo "$alerts" | head -1 | cut -c7-120)"
  fi
  lastalert=$alerts
  echo "$out" | grep '^CKPT' | while read -r _ name size mt; do
    if [ "$(cat $C/${RUN}_$name.meta 2>/dev/null)" != "$size $mt" ]; then
      perl -e 'alarm 900; exec @ARGV' colab download -s $S /content/esp32/runs/$RUN/$name $C/${RUN}_$name.part >/dev/null 2>&1
      if [ "$(stat -f %z $C/${RUN}_$name.part 2>/dev/null)" = "$size" ]; then
        mv $C/${RUN}_$name.part $C/${RUN}_$name; echo "$size $mt" > $C/${RUN}_$name.meta
        echo "$(date +%T) pulled $name" >> $D/watch.log
      else
        rm -f $C/${RUN}_$name.part; echo "$(date +%T) pull of $name incomplete, retry next loop" >> $D/watch.log
      fi
    fi
  done
  if (( n % 5 == 0 )); then pull; fi
  if echo "$out" | grep -q ALL_DONE; then
    pull
    perl -e 'alarm 900; exec @ARGV' colab download -s $S /content/esp32/runs/$RUN/last.pt $D/${RUN}_last.pt >/dev/null 2>&1
    ls -l $D/${RUN}_last.pt >> $D/watch.log 2>&1
    echo "$(date +%T) FINAL_PULLED $RUN" >> $D/watch.log
    notify "$RUN finished; session kept up to 3 h for a possible continuation"
    # keep the session alive (a winner from the multi-pass screen may continue on it) until
    # runs/colab_experts/release exists, a new run is started (ALL_DONE gone), or 3 h pass
    k=0
    while [ ! -f $D/release ] && (( k < 60 )); do
      sleep 180; k=$((k+1))
      o2=$(perl -e 'alarm 90; exec @ARGV' colab exec -s $S -f colab_progress.py 2>&1 | grep -viE "bearer|token")
      echo "$(date +%T) keepalive $k $(echo "$o2" | grep -E '^step ' | cut -c1-60)" >> $D/watch.log
      if ! echo "$o2" | grep -q ALL_DONE; then echo "$(date +%T) new run detected, watcher continues" >> $D/watch.log; break; fi
    done
    if [ -f $D/release ] || (( k >= 60 )); then
      colab stop -s $S >> $D/watch.log 2>&1; echo "$(date +%T) stopped session" >> $D/watch.log; rm -f $D/release; exit 0
    fi
    RUN=$(cat $D/current_run 2>/dev/null || echo $RUN); lastalert=""
  fi
  if echo "$out" | grep -q -i -E "not found|no active session"; then
    echo "$(date +%T) session gone" >> $D/watch.log; notify "Colab session gone"; exit 1
  fi
  sleep 120
done
