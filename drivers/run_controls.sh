# Replaces run_language.sh after language seed 1 turned out to produce gibberish after its first sentence,
# which the first-integer rule still counts as usable. Finishes language seed 1, scores five vision seeds in full,
# then trains language seeds 2-5 with the token-probability score only (it never reads past the rating).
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
while pgrep -f 'eval_mps.py.*language_seed1' >/dev/null; do sleep 10; done
tr_() { step "train $1_seed$2" $PY drivers/train_mps.py $2 out/$1_seed$2 --terms maps/terms_$1.txt && rm -rf out/$1_seed$2/adapter_v2_$1/checkpoints; }
ev() { step "eval $1" $PY drivers/eval_mps.py --no-base --adapter-dir out/$1 --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/$1; }
lp() { step "logprob $1" $PY repo/questionnaire_logprob.py score --device mps --instruments phq8 --adapter-dir out/$1 --out runs/logprob/$1 --resume; }
ev language_seed1; lp language_seed1
for s in 1 2 3 4 5; do tr_ vision $s && lp vision_seed$s && ev vision_seed$s; done
for s in 2 3 4 5; do tr_ language $s && lp language_seed$s; done
echo ALL_DONE $(date)
