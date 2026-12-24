cd $HOME/brain-lora-repro; export HF_HUB_OFFLINE=1
while pgrep -f "train_long.py 1 out/long_adhd1" >/dev/null; do sleep 5; done
F=out/long_adhd1/adapter_v2_adhd/final/adhd
venv/bin/python drivers/deep_tests.py --out runs/deep_mac --base long_adhd1=$F@1 adhd1=out/adhd_seed1/adapter_v2_adhd/final/adhd@0.5 adhd1=out/adhd_seed1/adapter_v2_adhd/final/adhd@1 dep1=out/seed1/adapter_v2_depression/final/depression@0.5 dep1=out/seed1/adapter_v2_depression/final/depression@1
echo PILOT_DONE
