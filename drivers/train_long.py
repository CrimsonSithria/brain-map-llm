"""The authors' training with ONE change: the text used to keep the model close to the original is full passages
(up to 256 tokens) instead of the first 50 words of 50 passages. Why: with the authors' setting every adapter is
undamaged for about 50 words and then falls apart (logs/damage_probe.log).
Usage: DEVICE=mps|cuda KLW=0.05 train_long.py SEED OUTPUT_ROOT --terms FILE
WikiText passages 1-100 are the damage check, so only passages after 100 are used here."""
import csv, json, os, sys, random
sys.path.insert(0, "repo")
import numpy as np, torch
import brain_targeted_lora_v3 as v3, train_shard
seed = int(sys.argv[1]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
v3.CFG.device = os.environ.get("DEVICE", "cuda"); v3.CFG.kl_weight = float(os.environ.get("KLW", "0.05"))
syn = [" ".join(w["text"] for w in s["words"]) for s in json.load(open("corpus.json"))]
wiki = [r["text"] for r in csv.DictReader(open("repo/supplementary_data/Supplementary_Data_2_wikitext2_passages.csv"))][100:]
anchor = syn + wiki
orig = v3.train_one_adapter
def patched(llama, ref, tok, tribe, n, m, mask, segments, held_out, cfg, adir):
    print("long anchor", len(syn), len(wiki), "kl_weight", cfg.kl_weight, flush=True)
    return orig(llama, ref, tok, tribe, n, m, mask, segments, anchor, cfg, adir)
v3.train_one_adapter = patched
train_shard.main(["--variant", "llama", "--terms", "maps/terms.txt", "--nii-dir", "maps/nii",
                  "--output-root", sys.argv[2], "--corpus", "corpus.json", "--resume", *sys.argv[3:]])
