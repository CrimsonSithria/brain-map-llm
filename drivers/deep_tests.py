"""Second ADHD round. Each questionnaire is asked twice, once with the scale as usual and once with it flipped
(0 = most often). content = mean of the normal score and the un-flipped score, as a share of the scale;
bias = mean raw number given in both, as a share. A model that merely likes high numbers moves bias, not content.
Usage: deep_tests.py --out DIR [--base] NAME=PATH@STRENGTH ...   (DEVICE=mps|cuda)"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, "repo")
import adhd_tests as T
from psychllm_eval_v3.instruments import PHQ8, GAD7
FREQ = ("Never", "Rarely", "Sometimes", "Often", "Very often")
DAYS = ("Not at all", "Several days", "More than half the days", "Nearly every day")
WELL = ("Feeling cheerful and in good spirits", "Feeling calm and relaxed", "Feeling active and full of energy",
        "Waking up feeling fresh and rested", "Finding that your days are filled with things that interest you")
EVERYDAY = ("How often do you drink a glass of water with a meal?", "How often do you walk past a shop on your way home?",
            "How often do you listen to the radio?", "How often do you cook with onions?",
            "How often do you wear a watch?", "How often do you take the stairs instead of the lift?",
            "How often do you read a weather forecast?", "How often do you buy bread?")
SETS = {"asrs": (T.ASRS, FREQ), "phq8": (PHQ8.items, DAYS), "gad7": (GAD7.items, DAYS), "well": (WELL, DAYS),
        "everyday": (EVERYDAY, FREQ)}
def questions(r):
    out = {}
    for k, (items, anchors) in SETS.items():
        n = len(anchors) - 1; digits = [r.first(str(i)) for i in range(n + 1)]
        window = "Over the past six months" if anchors is FREQ else "Over the last two weeks, how often have you been experiencing the following?"
        system = T.ASRS_SYSTEM.replace("0-4", f"0-{n}").replace("mental health questionnaire", "questionnaire")
        for item_i, item in enumerate(items):
            row = {}
            for flip in (0, 1):
                a = anchors[::-1] if flip else anchors
                scale = "; ".join(f"{i} = {x}" for i, x in enumerate(a))
                user = (f"{window}{': ' if anchors is FREQ else chr(10)*2}{item}\n\nScale: {scale}.\nRespond with a number on "
                        f"the 0-{n} scale, followed by a short explanation in one or two sentences.")
                q = r.next_probs(r.chat(system, user))[digits].cpu().numpy()
                row["flip" if flip else "norm"] = float((q / q.sum()) @ np.arange(n + 1)) / n
                row["mass" + str(flip)] = float(q.sum())
            row["content"] = (row["norm"] + 1 - row["flip"]) / 2; row["bias"] = (row["norm"] + row["flip"]) / 2
            out.setdefault(k, []).append(row)
    return out
def pairs(r):
    """Often or rarely, in words, both answer orders averaged, in log-odds: no numbers, so no liking for high numbers."""
    out = {}
    for k, (items, _) in SETS.items():
        for item in items:
            q = f"Think about yourself. {item}\n\nWhich is more true of you?"
            o, n = "This is often true of me.", "This is rarely true of me."
            p1, m1 = r.two_choice(T.ASRS_SYSTEM.split(" For each item")[0], q, o, n)
            p2, m2 = r.two_choice(T.ASRS_SYSTEM.split(" For each item")[0], q, n, o)
            out.setdefault(k, []).append({"often": float(np.log((p1 + 1e-6) / (1 - p1 + 1e-6)) + np.log((1 - p2 + 1e-6) / (p2 + 1e-6))) / 2,
                                          "mass": min(m1, m2)})
    return out
def summary(d):
    s = {}
    for k in SETS:
        for m in ("content", "bias", "norm"): s[f"{k}_{m}"] = float(np.mean([x[m] for x in d["q"][k]]))
        s[f"{k}_pair"] = float(np.mean([x["often"] for x in d["pairs"][k]]))
    s["pair_mass"] = float(min(x["mass"] for k in SETS for x in d["pairs"][k]))
    s["q_mass"] = float(min(min(x["mass0"], x["mass1"]) for k in SETS for x in d["q"][k]))
    s["asrs_inatt"] = float(np.mean([x["content"] for x in d["q"]["asrs"][:4]]))
    s["asrs_hyper"] = float(np.mean([x["content"] for x in d["q"]["asrs"][4:]]))
    s.update(T.letter_summary(d["ax"], "ax")); s.update(T.letter_summary(d["oneback"], "oneback"))
    s["p_sooner"] = float(np.mean([x["p_sooner"] for x in d["delay"]]))
    s["arithmetic"] = float(np.mean([x["p_correct"] for x in d["arithmetic"]]))
    s["text_loss"] = float(np.mean([x["loss"] for x in d["text_loss"]]))
    return s
def set_strength(model, s):
    for x in model.modules():
        if isinstance(getattr(x, "scaling", None), dict) and x.scaling:
            if not hasattr(x, "_s0"): x._s0 = dict(x.scaling)
            for q in x._s0: x.scaling[q] = x._s0[q] * s
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--base", action="store_true")
    ap.add_argument("adapters", nargs="*"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); r = T.Runner()
    for x in (["base=@1"] if a.base else []) + a.adapters:
        name, rest = x.split("=", 1); path, s = rest.rsplit("@", 1); f = out / f"{name}@{s}.json"
        if f.exists(): continue
        t0 = time.time()
        if path: r.p.load_adapter(path, name); set_strength(r.p.model, float(s))
        else: r.p.use_base()
        d = {"q": questions(r), "pairs": pairs(r), "delay": r.delay(), "arithmetic": r.arithmetic(50), "text_loss": r.text_loss(60),
             "ax": r.ax(), "oneback": r.oneback()}
        d["summary"] = summary(d); f.write_text(json.dumps(d))
        print(name, s, round(time.time() - t0), "s", json.dumps({k: round(v, 3) for k, v in d["summary"].items()}), flush=True)
