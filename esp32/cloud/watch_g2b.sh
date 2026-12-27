#!/bin/zsh
# Mac-side watcher for colab_g2b_screen.sh (Colab A100 session esp_g2): every 15 min colab_progress.py ->
# runs/g2b/progress.txt + watch.log. On ALL_DONE / TRAIN_EXITED / MD5_MISMATCH: pulls the run log, log.txt and
# setup.log (not the multi-GB checkpoint; a screen is judged by its val loss), then stops the session.
# Never requests a new GPU. Keeps a private copy of the CLI's session record and restores it after a false drop.
cd /path/to/ai-ml/esp32
S=esp_g2; RUN=g2b_w192l10_9x256; D=runs/g2b; mkdir -p $D
get() { perl -e 'alarm 1200; exec @ARGV' colab download -s $S /content/esp32/$1 $2.part >/dev/null 2>&1 && mv $2.part $2; }
SJ=~/.config/colab-cli/sessions.json; SB=~/.config/colab-cli/sessions_backup_$S.json; miss=0
keep() { python3 -c "import json,os,sys; d=json.load(open(sys.argv[1])); e=d.get(sys.argv[3])
if e: os.umask(0o077); json.dump(e, open(sys.argv[2],'w'))" $SJ $SB $S 2>/dev/null; }
restore() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d[sys.argv[3]]=json.load(open(sys.argv[2])); json.dump(d, open(sys.argv[1],'w'))" $SJ $SB $S 2>/dev/null; }
alive() { T=$(gcloud auth application-default print-access-token 2>/dev/null); curl -s -m 30 -H "Authorization: Bearer $T" -H "x-goog-user-project: ${COLAB_PROJECT:?set your Google Cloud project id}" https://colaboratory.googleapis.com/v1beta/runtimes | grep -q '"accelerator"'; }
while true; do
  out=$(perl -e 'alarm 120; exec @ARGV' colab exec -s $S -f colab_progress.py 2>&1 | grep -viE "bearer|token")
  if echo "$out" | grep -qiE "appears to be lost|no active session|not found"; then
    miss=$((miss+1))
    if [ -f $SB ] && alive; then restore; echo "$(date +%T) ALERT CLI dropped the session (miss $miss); API still lists the runtime, record restored" >> $D/watch.log
    else echo "$(date +%T) ALERT session not found (miss $miss), API lists no runtime" >> $D/watch.log; fi
    [ $miss -ge 4 ] && { echo "$(date +%T) session gone" >> $D/watch.log; exit 1; }
    sleep 120; continue
  fi
  miss=0; keep
  setup=$(perl -e 'alarm 90; exec @ARGV' colab exec -s $S -f /dev/stdin <<< 'import subprocess;print(subprocess.run("cd /content/esp32; cat setup.log 2>/dev/null; grep -h \"^eval iter\" runs/g2b_w192l10_9x256.out 2>/dev/null | cut -c1-70; grep -hE \"^iter\" runs/g2b_w192l10_9x256.out 2>/dev/null | tail -1 | cut -c1-90; grep -hiE \"error|Traceback|out of memory\" runs/g2b_w192l10_9x256.out 2>/dev/null | tail -2 | cut -c1-150", shell=True, capture_output=True, text=True).stdout)' 2>&1 | grep -viE "bearer|token")
  { echo "updated $(date '+%F %T')"; echo "$setup"; echo "$out"; } > $D/progress.txt
  echo "$(date +%T) $(echo "$setup" | grep -E '^iter|^eval' | tail -1 | cut -c1-120)" >> $D/watch.log
  if echo "$setup" | grep -qE "ALL_DONE|TRAIN_EXITED|MD5_MISMATCH"; then
    get runs/$RUN.out $D/$RUN.out; get runs/$RUN/log.txt $D/log.txt; get setup.log $D/setup.log
    colab stop -s $S >> $D/watch.log 2>&1; echo "$(date +%T) G2B_DONE, session stopped" >> $D/watch.log; exit 0
  fi
  sleep 900
done
