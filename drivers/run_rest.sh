# After run_all.sh: token-probability scores, seeds 2-5, and a scrambled-map control.
cd "$HOME/brain-lora-repro"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
guard() { "$@" & pid=$!; while kill -0 $pid 2>/dev/null; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  if [ "$free" -lt 8 ]; then echo "LOW_DISK ${free}GB, stopping"; kill $pid; fi; sleep 20; done; wait $pid; }
lp() { guard venv/bin/python repo/questionnaire_logprob.py score --device mps --instruments phq8 --adapter-dir "out/$1" --out "runs/logprob/$1" --resume || echo "LOGPROB_FAILED $1"; }
while pgrep -f drivers/run_all.sh >/dev/null; do sleep 10; done
date; lp seed1
for s in 2 3 4 5; do
  guard venv/bin/python drivers/train_mps.py $s out/seed$s || { echo "TRAIN_FAILED $s"; continue; }
  echo "TRAINED $s"; date; lp seed$s
done
guard venv/bin/python drivers/train_mps.py 1 out/seed1 --scrambled-from depression || echo "TRAIN_FAILED scrambled"
lp seed1
guard venv/bin/python drivers/eval_mps.py --adapter-dir out/seed1 --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/seed1 || echo 'EVAL_FAILED scrambled'
echo EVALUATED scrambled; date
for d in seed2 seed3 seed4 seed5; do
  guard venv/bin/python drivers/eval_mps.py --no-base --adapter-dir out/$d --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/$d || echo "EVAL_FAILED $d"
  echo "EVALUATED $d"; date
done
echo ALL_DONE
