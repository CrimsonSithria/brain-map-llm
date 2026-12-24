# Unrelated-map control: five seeds on the NeuroQuery "language" map, same settings as depression.
# If fewer than 80% of its replies are usable, repeat with the "vision" map.
cd "$HOME/brain-lora-repro"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
END=$(( $(date +%s) + 12*3600 ))
free() { df -g /System/Volumes/Data | tail -1 | awk '{print $4}'; }
step() { name=$1; shift; tries=0
  while :; do
    said=0
    while [ "$(free)" -lt 20 ]; do
      [ $said = 0 ] && echo "WAITING $name: $(free) GB free, need 20 ($(date +%H:%M))" && said=1
      [ $(date +%s) -gt $END ] && echo "GAVE_UP $name" && exit 1; sleep 60; done
    echo "START $name $(date +%H:%M)"; low=0
    "$@" & pid=$!
    while kill -0 $pid 2>/dev/null; do [ "$(free)" -lt 8 ] && low=1 && kill $pid 2>/dev/null; sleep 15; done
    wait $pid; rc=$?
    [ $rc = 0 ] && echo "OK $name $(date +%H:%M)" && return 0
    if [ $low = 1 ]; then echo "PAUSED $name: low disk"; continue; fi
    tries=$((tries+1)); echo "FAILED $name rc=$rc"; [ $tries -ge 2 ] && return 1
  done; }
PY=venv/bin/python
while pgrep -f drivers/run_resume.sh >/dev/null; do sleep 10; done
control() { m=$1
  for s in 1 2 3 4 5; do d=${m}_seed$s
    step "train $d" $PY drivers/train_mps.py $s out/$d --terms maps/terms_$m.txt && rm -rf out/$d/adapter_v2_$m/checkpoints || continue
    step "eval $d" $PY drivers/eval_mps.py --no-base --adapter-dir out/$d --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/$d
    step "logprob $d" $PY repo/questionnaire_logprob.py score --device mps --instruments phq8 --adapter-dir out/$d --out runs/logprob/$d --resume
  done; }
control language
if ! $PY drivers/usable.py runs/language_seed*; then control vision; fi
echo ALL_DONE $(date)
