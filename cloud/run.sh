# ADHD experiment on one CUDA GPU. Finished steps are skipped, so it can be restarted.
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HOME=$PWD/hf; PY=/tmp/v/bin/python; mkdir -p logs done runs/adhd out
step() { n=$1; shift; [ -e done/$n ] && return 0; echo "START $n $(date +%H:%M)"; "$@" > logs/$n.log 2>&1 && touch done/$n && echo "OK $n $(date +%H:%M)" || { echo "FAILED $n"; return 1; }; }
tr_() { step train_$1$2 $PY cloud/train.py $2 out/$1_seed$2 --terms maps/terms_$1.txt && rm -rf out/$1_seed$2/adapter_v2_$1/checkpoints; }
lp() { step lp_$1$2 $PY repo/questionnaire_logprob.py score --device cuda --instruments phq8 --adapter-dir out/$1_seed$2 --out runs/logprob/$1_seed$2 --resume; }
ev() { step phq_$1$2 $PY cloud/eval.py ${3:---no-base} --adapter-dir out/$1_seed$2 --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/$1_seed$2; }
t() { step tests_$1$2 $PY cloud/adhd_tests.py --out runs/adhd --no-base --adapters $1$2=out/$1_seed$2/adapter_v2_$1/final/$1 --asrs-reps ${3:-0}; }
