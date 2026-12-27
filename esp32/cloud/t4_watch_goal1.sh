#!/bin/bash
# watches the Goal 1 screen chain on Colab session esp_t4f: progress every 15 min, logs pulled at the end
cd /path/to/ai-ml/esp32; D=runs/goal1_screens; S=esp_t4f
while true; do
  out=$(colab exec -s $S -f /tmp/g1st.py 2>&1 | grep -viE "bearer|token")
  if echo "$out" | grep -qE "appears to be lost|No active sessions|not found"; then echo "$(date +%T) session gone" >> $D/watch.log; break; fi
  { echo "updated $(date '+%F %T')"; echo "$out"; } > $D/progress.txt
  echo "$(date +%T) $(echo "$out" | grep -E 'START|END|DATA|ALL_DONE|MD5' | tail -1)" >> $D/watch.log
  if echo "$out" | grep -q ALL_DONE; then
    for n in g1_4x64_onereq g1_4x64_early g1_4x32_onereq g1_2x64_early; do colab download -s $S /content/esp32/runs/$n.out $D/$n.out > /dev/null 2>&1; done
    echo "$(date +%T) ALL_PULLED" >> $D/watch.log
    colab stop -s $S >> $D/watch.log 2>&1; echo "$(date +%T) stopped session" >> $D/watch.log; break
  fi
  sleep 900
done
