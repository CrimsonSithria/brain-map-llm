"""Round 2 checks added AFTER seeing the results (not in the plan): the paper-style PHQ-8 change, and how well each map was learned.
Usage, from the repo root: python drivers/after2.py"""
import csv, glob, json, re
import numpy as np
from collections import defaultdict
from scipy import stats as S

R = {r["model"]: r for r in csv.DictReader(open("results/round2_a100/summary.csv"))}
b = float(R["base@1"]["phq8_norm"])
print("PHQ-8 change against the unadapted model, points per item (0-3), scale the normal way round, as the paper scores it")
G = {}
for p, name in (("old_", "round 1 training"), ("L0.05_", "repaired training")):
    for m in ("adhd", "depression", "anxiety", "memory", "music"):
        for s in ("1", "0.5", "0.25"):
            x = np.array([3 * (float(r["phq8_norm"]) - b) for k, r in R.items() if re.fullmatch(re.escape(p) + m + r"\d@" + re.escape(s), k)])
            if len(x): G[p, m, s] = x; print(f"{name}, {m}, strength {s}: {x.mean():+.3f}  p={S.ttest_1samp(x, 0).pvalue:.3f}  seeds {np.round(x, 3)}")
t = S.ttest_ind(G["old_", "depression", "1"], G["L0.05_", "depression", "1"], equal_var=False)
print(f"depression, round 1 minus repaired training: {G['old_', 'depression', '1'].mean() - G['L0.05_', 'depression', '1'].mean():+.3f} p={t.pvalue:.4f}")
print("\nMap fit (rank correlation with the target map, mean of the last 100 training steps)")
for p, name in (("results/round1_a100", "round 1 training"), ("results/round2_a100", "repaired training")):
    D = defaultdict(list)
    for f in sorted(glob.glob(p + "/training/*/adapter_v2_*/*training_log.json")):
        j = json.load(open(f)); D[j["adapter"] + (" (weight 0.5 pilot)" if "L0.5_" in f else "")].append(np.mean([np.mean(v) for v in j["rho"][-100:]]))
    for m, v in D.items(): print(f"{name}, {m}: {np.mean(v):.2f} (n={len(v)})")
