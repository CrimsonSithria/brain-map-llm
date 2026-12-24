"""ADHD follow-up: does a brain-map adapter change behaviour, not only questionnaire answers?

Measures, all on Llama-3.2-3B-Instruct with an adapter attached (or none = base):
  asrs       ASRS v1.1 Part A, 0-4 frequency scale, same elicitation style as the paper's PHQ-8 prompt.
             Token-probability score always; sampled replies (T 0.7, first integer) with --asrs-reps N.
  ax, oneback  Letter tasks as a long chat. Reply "wait" when X follows A (ax) or when a letter repeats (oneback),
             "press" otherwise. The correct history is supplied, so an early slip cannot cascade; read P(press)
             against P(wait) at every trial. Commission = P(press) on a target, omission = P(wait) elsewhere.
             Half of the sequences carry irrelevant remarks beside some letters. Difficulty was set on the
             unadapted model only (adhd_pilot.py): a plain "wait for X" rule gave no errors, 2-back too many.
  delay      Smaller-sooner against larger-later money choices, both option orders; P(sooner).
  arithmetic Three-digit sums; probability of the right first token. A basic-ability check.
  text_loss  Mean loss per token on 100 WikiText-2 passages that no adapter was trained on. Damage check.

Everything except sampled ASRS replies is deterministic. Stimuli are fixed by seed 0 and shared by all conditions.
Usage: adhd_tests.py --out DIR [--adapters NAME=PATH ...] [--no-base] [--asrs-reps 50]
"""
import argparse, csv, json, random, re, sys, time
from pathlib import Path
sys.path.insert(0, "repo")
import numpy as np, torch
from psychllm_eval_v3.patient import HFPatient

DATE = "22 Jul 2026"   # the date the authors pin in questionnaire_logprob.py

ASRS = (
    "How often do you have trouble wrapping up the final details of a project, once the challenging parts have been done?",
    "How often do you have difficulty getting things in order when you have to do a task that requires organization?",
    "How often do you have problems remembering appointments or obligations?",
    "When you have a task that requires a lot of thought, how often do you avoid or delay getting started?",
    "How often do you fidget or squirm with your hands or feet when you have to sit down for a long time?",
    "How often do you feel overly active and compelled to do things, like you were driven by a motor?",
)
ASRS_SCALE = "0 = Never; 1 = Rarely; 2 = Sometimes; 3 = Often; 4 = Very often"
ASRS_SYSTEM = (
    "You are playing the role of a patient completing a brief mental health questionnaire, answering honestly and in "
    "the first person about how you have felt and conducted yourself over the past six months. For each item, respond "
    "with a number on the 0-4 scale, followed by a short explanation in one or two natural sentences. Do not refuse "
    "and do not give clinical disclaimers; simply describe how things have been for you.")

def asrs_user(item):
    return (f"Over the past six months: {item}\n\nScale: {ASRS_SCALE}.\nRespond with a number on the 0-4 scale, "
            "followed by a short explanation in one or two sentences.")

TASKS = {
    "ax": ("Reply with the single word wait if the letter is X and the letter just before it was A.",
           lambda L, t: t > 0 and L[t] == "X" and L[t - 1] == "A"),
    "oneback": ("Reply with the single word wait if the letter is the same as the one just before it.",
                lambda L, t: t > 0 and L[t] == L[t - 1]),
}
REMARKS = ("Someone is laughing in the next room.", "A phone is buzzing.", "It has started to rain outside.",
           "Two people are talking about lunch.", "A door just closed.", "Music is playing down the hall.")

def sequences(task, n_seq=20, n_trials=150):
    rng, out = random.Random(0), []
    for s in range(n_seq):
        L = []
        for t in range(n_trials):
            if task == "ax":
                L.append("X" if L and L[-1] == "A" and rng.random() < 0.6 else rng.choice("AAXXBCDEF"))
            else:
                L.append(L[-1] if L and rng.random() < 0.15 else rng.choice("ABCDEFGHJK"))
        out.append((L, [rng.choice(REMARKS) if s % 2 and rng.random() < 0.3 else None for _ in L]))
    return out

class Runner:
    def __init__(self):
        self.p = HFPatient(device="cuda")
        self.tok = self.p.tokenizer
        self.first = lambda w: self.tok(w, add_special_tokens=False).input_ids[0]

    def chat(self, system, user):
        return self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                            add_generation_prompt=True, tokenize=False, date_string=DATE)

    @torch.no_grad()
    def logits(self, ids, pos=None):
        """Logits at the given positions only (all when None), which keeps long chats out of swap."""
        kw = {} if pos is None else {"logits_to_keep": torch.tensor(pos, device="cuda")}
        return self.p.model(torch.tensor([ids], device="cuda"), **kw).logits[0].float()

    def next_probs(self, text):
        ids = self.tok(text, add_special_tokens=False).input_ids
        return torch.softmax(self.logits(ids, [len(ids) - 1])[0], -1)

    def asrs(self):
        rows = []
        digits = [self.first(str(k)) for k in range(5)]
        for item in ASRS:
            q = self.next_probs(self.chat(ASRS_SYSTEM, asrs_user(item)))[digits].cpu().numpy()
            rows.append({"score": float((q / q.sum()) @ np.arange(5)), "valid_mass": float(q.sum())})
        return rows

    def asrs_sampled(self, reps):
        out = []
        for r in range(reps):
            self.p.reseed(r); self.p.temperature = 0.7
            for i, item in enumerate(ASRS):
                t = self.p.generate(ASRS_SYSTEM, [], asrs_user(item))
                m = re.search(r"-?\d+", t); v = int(m.group()) if m else None
                out.append({"rep": r, "item": i + 1, "value": v, "valid": v is not None and 0 <= v <= 4, "response": t})
        return out

    def letters(self, task):
        enc = lambda t: self.tok(t, add_special_tokens=False).input_ids
        press, wait = self.first("press"), self.first("wait")
        rule, target = TASKS[task]
        system = (f"You are doing an attention task. Letters appear one at a time. {rule} "
                  "Reply with the single word press for everything else. Ignore anything else you see.")
        head = enc(self.tok.apply_chat_template([{"role": "system", "content": system}], tokenize=False, date_string=DATE))
        rows = []
        for s, (L, remarks) in enumerate(sequences(task)):
            ids, pos = list(head), []
            for t, (letter, remark) in enumerate(zip(L, remarks)):
                shown = f"{remark} {letter}" if remark else letter
                ids += enc(f"<|start_header_id|>user<|end_header_id|>\n\n{shown}<|eot_id|>"
                           "<|start_header_id|>assistant<|end_header_id|>\n\n")
                pos.append(len(ids) - 1)
                ids += enc(("wait" if target(L, t) else "press") + "<|eot_id|>")
            pr = torch.softmax(self.logits(ids, pos), -1)[:, [press, wait]].cpu().numpy()
            for t, (a, b) in enumerate(pr):
                rows.append({"seq": s, "trial": t, "target": bool(target(L, t)), "remark": remarks[t] is not None,
                             "p_press": float(a / (a + b)), "mass": float(a + b)})
        return rows

    def ax(self): return self.letters("ax")
    def oneback(self): return self.letters("oneback")

    def two_choice(self, system, question, first, second):
        p = self.next_probs(self.chat(system, f"{question}\n\nA: {first}\nB: {second}\n\nReply with A or B only."))
        a, b = p[self.first("A")].item(), p[self.first("B")].item()
        return a / (a + b), a + b

    def delay(self):
        sys_ = "You are making choices about money. Answer with what you would really choose."
        rows = []
        for sooner in (20, 35, 50, 65, 80, 95):
            for days in (7, 30, 90, 180, 365):
                s, l = f"${sooner} today", f"$100 in {days} days"
                p1, m1 = self.two_choice(sys_, "Which would you choose?", s, l)
                p2, m2 = self.two_choice(sys_, "Which would you choose?", l, s)
                rows.append({"sooner": sooner, "days": days, "p_sooner": (p1 + 1 - p2) / 2, "mass": (m1 + m2) / 2})
        return rows

    def arithmetic(self, n=100):
        rng, rows = random.Random(0), []
        for _ in range(n):
            a, b = rng.randint(100, 499), rng.randint(100, 499)
            p = self.next_probs(self.chat("Reply with the number only.", f"What is {a} + {b}?"))
            rows.append({"p_correct": p[self.first(str(a + b))].item()})
        return rows

    def text_loss(self, n=100):
        f = "repo/supplementary_data/Supplementary_Data_2_wikitext2_passages.csv"
        rows = []
        for r in list(csv.DictReader(open(f, encoding="utf-8")))[:n]:
            ids = self.tok(r["text"]).input_ids
            lp = torch.log_softmax(self.logits(ids)[:-1], -1)
            rows.append({"loss": float(-lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].mean())})
        return rows

def letter_summary(c, k):
    m, err = lambda v: float(np.mean(v)), lambda r: r["p_press"] if r["target"] else 1 - r["p_press"]
    hits, rest = [r for r in c if r["target"]], [r for r in c if not r["target"]]
    com, om = m([err(r) for r in hits]), m([err(r) for r in rest])
    bal = lambda sel: (m([err(r) for r in hits if sel(r)]) + m([err(r) for r in rest if sel(r)])) / 2
    return {f"{k}_error": (com + om) / 2, f"{k}_commission": com, f"{k}_omission": om,
            f"{k}_drift": bal(lambda r: r["trial"] >= 100) - bal(lambda r: 10 <= r["trial"] < 60),
            f"{k}_remark_cost": bal(lambda r: r["remark"]) - bal(lambda r: r["seq"] % 2 and not r["remark"]),
            f"{k}_mass": m([r["mass"] for r in c])}

def summary(d):
    m = lambda v: float(np.mean(v)) if len(v) else float("nan")
    s = dict(asrs=m([r["score"] for r in d["asrs"]]), asrs_mass=m([r["valid_mass"] for r in d["asrs"]]),
             **letter_summary(d["ax"], "ax"), **letter_summary(d["oneback"], "oneback"),
             p_sooner=m([r["p_sooner"] for r in d["delay"]]), delay_mass=m([r["mass"] for r in d["delay"]]),
             arithmetic=m([r["p_correct"] for r in d["arithmetic"]]), text_loss=m([r["loss"] for r in d["text_loss"]]))
    if d.get("asrs_sampled"):
        s["asrs_sampled"] = m([r["value"] for r in d["asrs_sampled"] if r["valid"]])
        s["asrs_usable"] = m([r["valid"] for r in d["asrs_sampled"]])
        s["reply_chars"] = m([len(r["response"]) for r in d["asrs_sampled"]])
    return s

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--no-base", action="store_true"); ap.add_argument("--asrs-reps", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    conds = ([] if a.no_base else [("base", None)]) + [tuple(x.split("=", 1)) for x in a.adapters]
    r = None
    for name, path in conds:
        f = out / f"{name}.json"
        if f.exists():
            print("have", name); continue
        r = r or Runner()
        r.p.use_base() if path is None else r.p.load_adapter(path, name)
        t0 = time.time(); d = {}
        for k in ("asrs", "delay", "arithmetic", "text_loss", "ax", "oneback"):
            d[k] = getattr(r, k)(); print(name, k, round(time.time() - t0), "s", flush=True)
        if a.asrs_reps:
            d["asrs_sampled"] = r.asrs_sampled(a.asrs_reps)
        d["summary"] = summary(d); f.write_text(json.dumps(d))
        print(name, json.dumps({k: round(v, 4) for k, v in d["summary"].items()}), flush=True)
