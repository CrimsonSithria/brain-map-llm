# Recipes

These steps are written up from the commands and scripts we ran. The whole sequence has not been replayed from an empty
machine. Several scripts expect this repository to sit at `~/brain-lora-repro`, and all paths are relative to its top folder.

## 0. Before you start
1. Ask for access to [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) and
   [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) on Hugging Face, then run `hf auth login`.
2. Clone: `git clone https://github.com/CrimsonSithria/brain-map-llm ~/brain-lora-repro && cd ~/brain-lora-repro`

## 1. Set up a Mac (Apple silicon, 48 GB used, about 55 GB of disk)
```bash
bash setup.sh                              # authors' code and TRIBE v2 at fixed commits, two Python environments, maps
venv/bin/python drivers/check_access.py    # downloads three small files; each should print OK
hf download meta-llama/Llama-3.2-3B; hf download meta-llama/Llama-3.2-3B-Instruct; hf download facebook/tribev2
venv/bin/python drivers/make_corpus.py     # should print 325 segments
venv/bin/python drivers/check_mps_numerics.py   # Mac GPU against CPU
```

## 2. Reproduce the depression result
```bash
bash drivers/run_all.sh                    # train seed 1, then 50 PHQ-8 questionnaires for it and the unadapted model
for s in 2 3 4 5; do
  venv/bin/python drivers/train_mps.py $s out/seed$s
  venv/bin/python drivers/eval_mps.py --no-base --adapter-dir out/seed$s --instruments phq8 --temperatures 0.7 --n-reps 50 --resume --out runs/seed$s
done
venv/bin/python drivers/analyse.py runs/seed1 runs/seed2 runs/seed3 runs/seed4 runs/seed5
```
Token-probability scoring, much faster and with no sampling noise:
```bash
venv/bin/python repo/questionnaire_logprob.py score --device mps --instruments phq8 --adapter-dir out/seed1 --out runs/logprob/seed1 --resume
```

## 3. Train and test any map
Put a [NeuroQuery](https://neuroquery.org) term in `maps/terms_NAME.txt`, with its map in `maps/nii/` (see `setup.sh`). Then:
```bash
venv/bin/python drivers/train_mps.py 1 out/NAME_seed1 --terms maps/terms_NAME.txt
venv/bin/python drivers/adhd_tests.py --out runs/adhd --adapters NAME1=out/NAME_seed1/adapter_v2_NAME/final/NAME
```
Read some written replies before trusting any score.

## 4. Round 1 on a GPU
Used one 80 GB A100 with 32 GB of system memory, 15 models trained and tested.
```bash
bash cloud/prep_cpu.sh                     # no GPU needed
# download the three models with HF_HOME=$PWD/hf, also without a GPU
bash cloud/setup_gpu.sh                    # makes /tmp/v; needs a machine image that already has CUDA torch
nohup bash cloud/go.sh > go.log 2>&1 &     # ends with ALL_DONE
/tmp/v/bin/python cloud/plan.py            # the analysis fixed in ADHD_PLAN.md
```
If `setup_gpu.sh` fails on `torchmetrics` or `torchvision`, use the install lines at the top of `cloud/r2.sh`, which are the
versions that worked. Remove the GPU as soon as `ALL_DONE` appears.

## 5. Find where a model breaks
```bash
venv/bin/python drivers/damage_probe.py    # loss at strengths 0 to 1, first 20 tokens against the rest
```

## 6. Round 2: repaired training and flipped scales
`train_long.py` changes one thing in the authors' training: the text that keeps the model close to the original is full
passages (up to 256 tokens), not the first 50 words. `deep_tests.py` asks each questionnaire with the scale both ways.
```bash
nohup bash cloud/r2.sh > r2.log 2>&1 &     # needs round 1's adapters in out/; ends with R2_DONE
```
Do not run `train_long.py` on a 48 GB Mac.

## 7. Write a direction into weights with an SAE
`drivers/sae_focus.py` finds "focused" and "distracted" features in Qwen3-1.7B using
`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50`, writes one direction into layer 18, and compares it with random directions of the
same size and with a prompt. The commands are in the note at the top of the file.

## 8. Focus and thinking-layer traces on Qwen3-4B (Modal)
Requires Modal credentials (`pip install "modal[api-proxy-support]"`) and uses the Modal Volume `focus-qwen`. The wrappers
run on a single A10G with hard wall-clock limits and no retries. Pass the git commit SHA you want recorded:
```bash
modal run --detach modal/focus_gate.py --commit <sha>
modal run --detach modal/focus_flow.py --commit <sha> --tag flow_v3
modal run modal/flow_check.py --tag flow_v3                  # CPU summary on the Volume
modal run --detach modal/focus_think.py --commit <sha>
modal run --detach modal/focus_think2.py --commit <sha>
modal run modal/fetch_results.py --src runs/gate --dest results/modal/focus
```
Free CPU pipeline checks can be run locally with `Qwen/Qwen3-0.6B` before spending Modal credits:
```bash
python focus/gate.py --model Qwen/Qwen3-0.6B --split find --out results/focus/tiny_gate
python focus/flow.py --model Qwen/Qwen3-0.6B --split find --out results/focus/tiny_flow
```
Note: the Modal wrappers currently install unpinned `torch`, `transformers`, and `accelerate`. Pin versions if you need
exact environment reproduction.

