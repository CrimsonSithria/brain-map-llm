"""Round 2 analysis, exactly as fixed in ADHD_PLAN2.md. Written and pushed before the 25-model run finished.
Usage: python drivers/analyse2.py results/round2_a100/summary.csv
Main tests: one value per trained model (n = 5 per map), Welch t, two-sided, Holm over the three."""
import csv, re, sys
import numpy as np
from scipy import stats as S

MAPS = ("adhd", "depression", "anxiety", "memory", "music"); STRENGTHS = ("1", "0.5", "0.25")
rows = {}
for r in csv.DictReader(open(sys.argv[1])):
    rows[r["model"]] = {k: float(v) for k, v in r.items() if k != "model" and v}
base = rows["base@1"]

def get(prefix, m, s):
    return {int(x.group(1)): v for k, v in rows.items() if (x := re.fullmatch(rf"{re.escape(prefix)}{m}(\d)@{re.escape(s)}", k))}
def col(d, f): return np.array([f(d[i]) for i in sorted(d)])
def welch(x, y):
    t = S.ttest_ind(x, y, equal_var=False); c = t.confidence_interval()
    return x.mean() - y.mean(), c.low, c.high, t.pvalue
def holm(p):
    o = np.argsort(p); h = np.zeros(len(p)); r = 0
    for k, i in enumerate(o): r = max(r, min(1, p[i] * (len(p) - k))); h[i] = r
    return h

def table(prefix, maps, strengths):
    K = ("text_loss", "ax_mass", "q_mass", "asrs_content", "phq8_content", "gad7_content", "well_content", "everyday_content",
         "asrs_bias", "phq8_bias", "asrs_pair", "phq8_pair", "gad7_pair", "well_pair", "ax_error", "oneback_error", "p_sooner", "arithmetic",
         "asrs_inatt", "asrs_hyper")
    print("map strength n " + " ".join(K)); print("base 0 1 " + " ".join(f"{base[k]:.3f}" for k in K))
    for s in strengths:
        for m in maps:
            d = get(prefix, m, s)
            if d: print(m, s, len(d), " ".join(f"{col(d, lambda r: r[k]).mean():.3f}" for k in K))

new = "L0.05_"
print("== New models (repaired training)"); table(new, MAPS, STRENGTHS)
print("\n== Round 1 models at three strengths"); table("old_", ("adhd", "depression", "memory"), STRENGTHS)

judged = None
for s in STRENGTHS:
    ok = True
    for m in MAPS:
        d = get(new, m, s)
        if len(d) != 5: print(f"INCOMPLETE {m}@{s}: {len(d)} of 5"); ok = False; continue
        ok &= (col(d, lambda r: r["text_loss"]).mean() <= base["text_loss"] + 0.3 and col(d, lambda r: r["ax_mass"]).mean() >= 0.9
               and col(d, lambda r: r["q_mass"]).mean() >= 0.8)
    if ok: judged = s; break
print("\nStrength judged:", judged)
if judged is None: sys.exit("No strength passes for every map: no main test is claimed.")

D = {m: get(new, m, judged) for m in MAPS}
pool = lambda ms, f: np.concatenate([col(D[m], f) for m in ms])
distress = lambda k: (lambda r: (r["phq8_" + k] + r["gad7_" + k]) / 2)
specific = lambda k: (lambda r: r["asrs_" + k] - (r["phq8_" + k] + r["gad7_" + k]) / 2)
ax = lambda r: r["ax_error"]
T = [("1 distress: depression+anxiety vs memory+music", ("depression", "anxiety"), ("memory", "music"), distress),
     ("2 ADHD answers: ADHD vs depression+anxiety", ("adhd",), ("depression", "anxiety"), specific)]
res = [welch(pool(a, f("content")), pool(b, f("content"))) for _, a, b, f in T] + [welch(pool(("adhd",), ax), pool(MAPS[1:], ax))]
names = [t[0] for t in T] + ["3 letter-task error: ADHD vs the other four"]
print("\n== Main tests (difference, 95% CI, p, Holm p). Positive = as predicted")
for n, r, h in zip(names, res, holm([r[3] for r in res])): print(f"{n}: {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] p={r[3]:.4f} Holm={h:.4f}")
print("Repeat in words (log-odds); a claim for 1 or 2 needs the same direction here")
for (n, a, b, f), r in zip(T, res):
    q = welch(pool(a, f("pair")), pool(b, f("pair"))); print(f"{n}: {q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}] p={q[3]:.4f} same direction: {q[0] * r[0] > 0}")

print("\n== Secondary, uncorrected: each map against the unadapted model (difference, p)")
for k in ("asrs_content", "phq8_content", "gad7_content", "asrs_bias", "phq8_bias", "gad7_bias", "asrs_pair", "phq8_pair", "gad7_pair",
          "well_content", "well_pair", "everyday_content", "everyday_pair", "ax_error", "oneback_error", "p_sooner", "asrs_inatt", "asrs_hyper", "text_loss"):
    print(k, " ".join(f"{m}:{(x := col(D[m], lambda r: r[k])).mean() - base[k]:+.4f}(p={S.ttest_1samp(x, base[k]).pvalue:.3f})" for m in MAPS))
