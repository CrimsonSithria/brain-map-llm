cd "$HOME/brain-lora-repro"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60
for i in $(seq 1 60); do
venv/bin/python -c "
from huggingface_hub import snapshot_download
for r in ['meta-llama/Llama-3.2-3B','meta-llama/Llama-3.2-3B-Instruct']:
    print(snapshot_download(r, ignore_patterns=['original/*'], max_workers=2))" && ok=1 && break
sleep 60; done
[ "$ok" = 1 ] || { echo DOWNLOAD_FAILED; exit 1; }
echo DOWNLOADED; date
venv/bin/python drivers/train_mps.py 1 out/seed1 || { echo TRAIN_FAILED; exit 1; }
echo TRAINED; date
venv/bin/python drivers/eval_mps.py --adapter-dir out/seed1 --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/seed1 || { echo EVAL_FAILED; exit 1; }
echo EVALUATED; date
