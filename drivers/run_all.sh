# Train seed 1, then score PHQ-8 for the unadapted model and the depression adapter.
cd "$HOME/brain-lora-repro"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
guard() { "$@" & pid=$!; while kill -0 $pid 2>/dev/null; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')
  if [ "$free" -lt 8 ]; then echo "LOW_DISK ${free}GB, stopping"; kill $pid; fi; sleep 20; done; wait $pid; }
date
guard venv/bin/python drivers/train_mps.py 1 out/seed1 || { echo TRAIN_FAILED; exit 1; }
echo TRAINED; date
guard venv/bin/python drivers/eval_mps.py --adapter-dir out/seed1 --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/seed1 || { echo EVAL_FAILED; exit 1; }
echo EVALUATED; date
