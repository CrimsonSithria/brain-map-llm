# Finish the seed-1 comparison, then seeds 2-5 and the scrambled control.
# Each step waits for 20 GB free, stops if free space drops below 8 GB, and is retried when space returns.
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
ev() { step "eval $1" $PY drivers/eval_mps.py $2 --adapter-dir out/$1 --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/$1; }
lp() { step "logprob $1" $PY repo/questionnaire_logprob.py score --device mps --instruments phq8 --adapter-dir out/$1 --out runs/logprob/$1 --resume; }
ev seed1; lp seed1
for s in 2 3 4 5; do step "train $s" $PY drivers/train_mps.py $s out/seed$s && rm -rf out/seed$s/adapter_v2_depression/checkpoints && ev seed$s --no-base && lp seed$s; done
step "train scrambled" $PY drivers/train_mps.py 1 out/seed1 --scrambled-from depression && ev seed1 && lp seed1
echo ALL_DONE $(date)
