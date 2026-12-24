"""Where does the damage sit? Per-token loss of base and Instruct Llama with an adapter at several strengths,
on WikiText passages, synthetic training-style passages, and chat-formatted text."""
import csv, json, sys, os
import numpy as np, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
D = "mps"
A = {"adhd1": "out/adhd_seed1/adapter_v2_adhd/final/adhd", "dep1": "out/seed1/adapter_v2_depression/final/depression"}
wiki = [r["text"] for r in list(csv.DictReader(open("repo/supplementary_data/Supplementary_Data_2_wikitext2_passages.csv")))[:25]]
syn = [" ".join(w["text"] for w in s["words"]) for s in json.load(open("corpus.json"))[300:325]]
for name in ("meta-llama/Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct"):
    tok = AutoTokenizer.from_pretrained(name)
    base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(D).eval()
    @torch.no_grad()
    def loss(m, texts):
        o = []
        for t in texts:
            ids = torch.tensor([tok(t).input_ids[:256]], device=D)
            lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1)
            o.append(-lp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].cpu().numpy())
        first = np.mean([x[:20].mean() for x in o]); rest = np.mean([x[20:].mean() for x in o if len(x) > 20])
        return round(float(np.mean([x.mean() for x in o])), 2), round(float(first), 2), round(float(rest), 2)
    print(name.split("-")[-1], "none", "wiki", loss(base, wiki), "syn", loss(base, syn), flush=True)
    for k, p in A.items():
        m = PeftModel.from_pretrained(base, p).eval()
        L = [x for x in m.modules() if hasattr(x, "scaling") and isinstance(x.scaling, dict) and x.scaling]
        s0 = [dict(x.scaling) for x in L]
        for s in (0.25, 0.5, 0.75, 1.0):
            for x, z in zip(L, s0):
                for q in z: x.scaling[q] = z[q] * s
            print(name.split("-")[-1], k, s, "wiki", loss(m, wiki), "syn", loss(m, syn), flush=True)
        base = m.unload()
    del base; torch.mps.empty_cache()
