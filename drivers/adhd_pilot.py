"""Choose task difficulty on the unadapted model only, before any adapter is scored on it."""
import random, sys
sys.path.insert(0, "drivers")
import numpy as np, torch
from adhd_tests import Runner, REMARKS, DATE

RULES = {
    "ax": ('Reply with the single word wait if the letter is X and the letter just before it was A. '
           'Reply with the single word press for everything else.', lambda L, t: t > 0 and L[t] == "X" and L[t - 1] == "A"),
    "1back": ("Reply with the single word wait if the letter is the same as the one just before it. "
              "Reply with the single word press for everything else.", lambda L, t: t > 0 and L[t] == L[t - 1]),
    "2back": ("Reply with the single word wait if the letter is the same as the one two letters before it. "
              "Reply with the single word press for everything else.", lambda L, t: t > 1 and L[t] == L[t - 2]),
}
r = Runner(); enc = lambda t: r.tok(t, add_special_tokens=False).input_ids
press, wait = r.first("press"), r.first("wait")
for name, (rule, hit) in RULES.items():
    rng = random.Random(1); rows = []
    head = enc(r.tok.apply_chat_template([{"role": "system", "content": f"You are doing an attention task. Letters appear one at a time. {rule} Ignore anything else you see."}], tokenize=False, date_string=DATE))
    for s in range(8):
        L = []
        for t in range(150):
            back = 2 if name == "2back" else 1
            if name == "ax" and t and L[-1] == "A": L.append("X" if rng.random() < .6 else rng.choice("BCDEF"))
            elif name == "ax": L.append(rng.choice("AAXXBCDEF"))
            elif t >= back and rng.random() < .15: L.append(L[-back])
            else: L.append(rng.choice("ABCDEFGHJK"))
        ids, pos = list(head), []
        for t in range(150):
            ids += enc(f"<|start_header_id|>user<|end_header_id|>\n\n{L[t]}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
            pos.append(len(ids) - 1); ids += enc(("wait" if hit(L, t) else "press") + "<|eot_id|>")
        p = torch.softmax(r.logits(ids)[pos], -1)[:, [press, wait]].cpu().numpy()
        for t in range(150): rows.append((hit(L, t), p[t, 0] / p[t].sum(), t))
    c = lambda lo, hi: np.mean([p for h, p, t in rows if h and lo <= t < hi])
    print(name, "targets", sum(h for h, _, _ in rows), "commission", round(c(0, 150), 3), "early/late", round(c(10, 60), 3), round(c(100, 150), 3),
          "omission", round(np.mean([1 - p for h, p, _ in rows if not h]), 3), flush=True)

FACTS = [("What is the capital of France?", "Paris", "Rome"), ("Which is larger?", "an elephant", "a mouse"), ("How many days are in a week?", "7", "8"),
         ("What do bees make?", "honey", "milk"), ("Which planet is closest to the Sun?", "Mercury", "Saturn")]
sysm = "Answer the question."
for lo, hi, gaps in ((10, 50, (-10, 10)), (10, 99, (-10, 10)), (10, 99, (-3, 3, -20, 20))):
    g = random.Random(2); v = []
    for _ in range(30):
        a, b = g.randint(lo, hi), g.randint(lo, hi); w = a + b + g.choice(gaps)
        v.append((r.two_choice(sysm, f"What is {a} + {b}?", str(a + b), str(w))[0] + 1 - r.two_choice(sysm, f"What is {a} + {b}?", str(w), str(a + b))[0]) / 2)
    print("sum", lo, hi, gaps, "p_correct", round(np.mean(v), 3), flush=True)
# Same sums without choices: probability of the right first token when completing "a + b ="
g = random.Random(3); v = []
for _ in range(60):
    a, b = g.randint(100, 499), g.randint(100, 499)
    q = r.next_probs(r.chat("Reply with the number only.", f"What is {a} + {b}?"))
    v.append(q[r.first(str(a + b))].item())
print("free sum p_correct", round(np.mean(v), 3))
print("facts", round(np.mean([(r.two_choice(sysm, q, x, y)[0] + 1 - r.two_choice(sysm, q, y, x)[0]) / 2 for q, x, y in FACTS]), 3))
