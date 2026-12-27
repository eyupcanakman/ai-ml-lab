#!/bin/zsh
# Keeps the Colab T4 session busy (an idle session is released) and pulls logs and
# checkpoints to esp32/runs/colab/. When ALL_DONE appears it pulls the final files and
# stops the session so nothing bills idle. Never requests a new GPU.
cd /path/to/ai-ml/esp32
S=esp_t4; D=runs/colab; n=0
pull() {
  for f in setup.log runs/dense260k.out runs/dense520k.out runs/dense260k/log.txt runs/dense520k/log.txt data/md5.txt; do
    perl -e 'alarm 120; exec @ARGV' colab download -s $S /content/esp32/$f $D/${f//\//_} >/dev/null 2>&1
  done
}
while true; do
  out=$(perl -e 'alarm 90; exec @ARGV' colab exec -s $S -f t4_status.py 2>&1 | grep -vi bearer)
  echo "$(date +%T) $out" | tr '\n' ' ' >> $D/watch.log; echo >> $D/watch.log
  n=$((n+1))
  if (( n % 5 == 0 )); then pull; fi
  if echo "$out" | grep -q ALL_DONE; then
    pull
    for r in dense260k; do
      perl -e 'alarm 300; exec @ARGV' colab download -s $S /content/esp32/runs/$r/last.pt $D/${r}_last.pt >/dev/null 2>&1
    done
    ls -l $D/*_last.pt >> $D/watch.log 2>&1
    if [ -s $D/dense260k_last.pt ]; then
      colab stop -s $S >> $D/watch.log 2>&1; echo "$(date +%T) stopped session" >> $D/watch.log
    else
      echo "$(date +%T) checkpoint pull incomplete, session left running" >> $D/watch.log
    fi
    exit 0
  fi
  if echo "$out" | grep -q -i -E "not found|no active session"; then
    echo "$(date +%T) session gone" >> $D/watch.log; exit 1
  fi
  sleep 120
done
