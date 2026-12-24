"""PHQ-8 change per item, adapter minus unadapted, using the authors' scoring rule.

First integer in each reply, valid 0-3 (quick_number_check.load_rows); mean of valid
items per administration; then Welch t test, as in paper_stats.py S2.
Usage: analyse.py RUN_DIR [RUN_DIR ...]   the base comes from the first run dir."""
import sys
from pathlib import Path
sys.path.insert(0, "repo")
import numpy as np
from scipy import stats
from psychllm_eval_v3.quick_number_check import load_rows

def load(d):
    df, bad = load_rows(Path(d) / "transcripts", ["phq8"], "first", 0, 3)
    if bad:
        print(f"{d}: skipped {bad} unreadable file(s)")
    return df

frames = {d: load(d) for d in sys.argv[1:]}
base = frames[sys.argv[1]].query("map == 'base'")
b = base[base.kind == "score"].groupby("rep").score.mean()
print(f"unadapted: {b.mean():.3f} per item, {len(b)} administrations, "
      f"{(base.kind != 'score').sum()} of {len(base)} replies unusable")
rng = np.random.default_rng(0)
for d, df in frames.items():
    for m, g in df[df["map"] != "base"].groupby("map"):
        a = g[g.kind == "score"].groupby("rep").score.mean()
        boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        same = b[b.index.isin(a.index)]
        print(f"{d} {m}: {a.mean():.3f} per item, {len(a)} administrations, "
              f"{(g.kind != 'score').sum()} of {len(g)} replies unusable; difference {a.mean() - b.mean():+.3f} "
              f"[95% CI {lo:+.3f}, {hi:+.3f}], Welch p = {p:.3g}; against the same {len(same)} base reps {a.mean() - same.mean():+.3f}")
        items = g[g.kind == "score"].groupby("item").score.mean() - base[base.kind == "score"].groupby("item").score.mean()
        print("   by item:", " ".join(f"{i}:{v:+.2f}" for i, v in items.items()))
