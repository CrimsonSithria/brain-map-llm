"""Run the authors' train_shard.py unmodified on Apple MPS, with a recorded seed.
Usage: train_mps.py SEED OUTPUT_ROOT [extra train_shard args]
Needs torch >= 2.16 here: 2.6 (TRIBE v2's pin) crashes on MPS in bfloat16."""
import sys, random
sys.path.insert(0, "repo")
import numpy as np, torch
import brain_targeted_lora_v3 as v3, train_shard
seed = int(sys.argv[1]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
v3.CFG.device = "cuda"
print("torch", torch.__version__, "seed", seed)
train_shard.main(["--variant", "llama", "--terms", "maps/terms.txt", "--nii-dir", "maps/nii",
                  "--output-root", sys.argv[2], "--corpus", "corpus.json", "--resume", *sys.argv[3:]])
