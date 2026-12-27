#!/bin/zsh
# Mac-side watcher for colab_g1final.sh (Colab T4 session esp_t4h): dense-64 screen, then the full run of the
# chosen design (run name read from the VM's current_run.txt once the screen has decided), then the queued
# route-from-0 screen (colab_rf0_screen.sh) before stopping the session.
# Every 15 min: colab_progress.py -> runs/g1full/progress.txt + watch.log; pulls every 20K-step checkpoint
# (405 MB each) so a lost session costs at most 20K steps; on ALL_DONE pulls last.pt, best.pt and the logs,
# then stops the session. Never requests a new GPU.
cd /path/to/ai-ml/esp32
S=esp_t4j; RUN="g1_4x64_d64_full"; D=runs/g1final; mkdir -p $D
get() { perl -e 'alarm 1200; exec @ARGV' colab download -s $S /content/esp32/$1 $2.part >/dev/null 2>&1 && mv $2.part $2; }
# The colab CLI forgets a session after one exec whose kernel connection times out, even when the VM is alive.
# Keep a private copy of this session's record (mode 600, next to the CLI's own file); on "not found", put it
# back while the Colab API still lists a runtime, and only report the session gone after 4 failed checks in a row.
SJ=~/.config/colab-cli/sessions.json; SB=~/.config/colab-cli/sessions_backup_$S.json; miss=0
keep() { python3 -c "import json,os,sys; d=json.load(open(sys.argv[1])); e=d.get(sys.argv[3])
if e: os.umask(0o077); json.dump(e, open(sys.argv[2],'w'))" $SJ $SB $S 2>/dev/null; }
restore() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d[sys.argv[3]]=json.load(open(sys.argv[2])); json.dump(d, open(sys.argv[1],'w'))" $SJ $SB $S 2>/dev/null; }
alive() { T=$(gcloud auth application-default print-access-token 2>/dev/null); curl -s -m 30 -H "Authorization: Bearer $T" -H "x-goog-user-project: ${COLAB_PROJECT:?set your Google Cloud project id}" https://colaboratory.googleapis.com/v1beta/runtimes | grep -q '"accelerator"'; }
lost() {  # $1: label. Returns 0 when the session really is gone.
  miss=$((miss+1))
  if [ -f $SB ] && alive; then restore; echo "$(date +%T) ALERT CLI dropped the session ($1, miss $miss); API still lists the runtime, record restored" >> $D/watch.log
  else echo "$(date +%T) ALERT session not found ($1, miss $miss), API lists no runtime" >> $D/watch.log; fi
  [ $miss -ge 4 ]
}
while true; do
  out=$(perl -e 'alarm 120; exec @ARGV' colab exec -s $S -f colab_progress.py 2>&1 | grep -viE "bearer|token")
  if echo "$out" | grep -qiE "appears to be lost|no active session|not found"; then
    if lost progress; then echo "$(date +%T) session gone" >> $D/watch.log; exit 1; fi
    sleep 120; continue
  fi
  miss=0; keep
  setup=$(perl -e 'alarm 90; exec @ARGV' colab exec -s $S -f /dev/stdin <<< 'import subprocess;print(subprocess.run("cd /content/esp32; cat setup.log current_run.txt 2>/dev/null; grep -h \"^eval iter\" runs/g1f_4x64_d64.out 2>/dev/null | cut -c1-60", shell=True, capture_output=True, text=True).stdout)' 2>&1 | grep -viE "bearer|token")
  if [ -z "$RUN" ] && echo "$setup" | grep -q "SCREEN d64"; then
    RUN=$(echo "$setup" | grep -oE "g1_4x64_d[0-9]+_full" | tail -1)
    get runs/g1f_4x64_d64.out $D/g1f_4x64_d64.out; echo "$(date +%T) screen done, full run $RUN" >> $D/watch.log
  fi
  { echo "updated $(date '+%F %T')"; echo "$setup"; echo "$out"; } > $D/progress.txt
  echo "$(date +%T) $(echo "$out" | grep -E '^step |^setup' | head -1 | cut -c1-150)" >> $D/watch.log
  echo "$out" | grep '^ALERT' | while read -r l; do echo "$(date +%T) $l" >> $D/watch.log; done
  [ -n "$RUN" ] && echo "$out" | grep -E '^CKPT ckpt_0[0-9]*[02468]0000\.pt' | while read -r _ name size mt; do
    [ -f $D/$name ] && [ "$(stat -f %z $D/$name)" = "$size" ] && continue
    get runs/$RUN/$name $D/$name
    if [ "$(stat -f %z $D/$name 2>/dev/null)" = "$size" ]; then echo "$(date +%T) pulled $name" >> $D/watch.log; else rm -f $D/$name; echo "$(date +%T) pull of $name failed, retry next check" >> $D/watch.log; fi
  done
  if echo "$out" | grep -qE "ALL_DONE|TRAIN_EXITED"; then
    for f in last.pt best.pt log.txt; do get runs/$RUN/$f $D/$f; done
    get runs/$RUN.out $D/$RUN.out; get setup.log $D/setup.log
    ls -l $D >> $D/watch.log
    if echo "$out" | grep -q ALL_DONE; then
      echo "$(date +%T) FINAL pulled; waiting for the queued route-from-0 screen" >> $D/watch.log
      while true; do  # the VM starts colab_rf0_screen.sh once setup.log says ALL_DONE
        sleep 900
        st=$(perl -e 'alarm 90; exec @ARGV' colab exec -s $S -f /dev/stdin <<< 'import subprocess;print(subprocess.run("cd /content/esp32; cat status.log 2>/dev/null; grep -h \"^eval iter\" runs/g1f_4x64_d64_rf0.out 2>/dev/null | cut -c1-60", shell=True, capture_output=True, text=True).stdout)' 2>&1 | grep -viE "bearer|token")
        if echo "$st" | grep -qiE "appears to be lost|no active session|not found"; then
          if lost screen; then echo "$(date +%T) session gone (screen)" >> $D/watch.log; exit 1; fi
          continue
        fi
        miss=0; keep
        echo "$(date +%T) rf0: $(echo "$st" | tail -1)" >> $D/watch.log
        if echo "$st" | grep -qE "ALL_DONE|MD5_MISMATCH"; then
          get runs/g1f_4x64_d64_rf0.out $D/g1f_4x64_d64_rf0.out; get status.log $D/rf0_status.log
          colab stop -s $S >> $D/watch.log 2>&1; echo "$(date +%T) RF0_DONE, session stopped" >> $D/watch.log; exit 0
        fi
      done
    fi
    echo "$(date +%T) TRAIN_EXITED: files pulled, session kept for a fix" >> $D/watch.log; exit 2
  fi
  sleep 900
done
