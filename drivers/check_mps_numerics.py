"""Do Llama logits on MPS bfloat16 match CPU bfloat16, single and padded, grad on and off?"""
import json, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
n = "meta-llama/Llama-3.2-3B"
tok = AutoTokenizer.from_pretrained(n); tok.pad_token = tok.eos_token
segs = json.load(open("corpus.json"))
txt = [" ".join(w["text"] for w in s["words"][:k]) for s, k in zip(segs[:4], (50, 35, 45, 50))]
enc = tok(txt, return_tensors="pt", padding=True); m = enc.attention_mask.bool()
out = {}
for d in ("cpu", "mps"):
    mod = AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16).to(d).eval()
    e = {k: v.to(d) for k, v in enc.items()}
    with torch.no_grad(): out[d] = mod(**e).logits.float().cpu()
    if d == "mps": out["mps_grad"] = mod(**e).logits.detach().float().cpu()
    del mod
def cmp(a, b):
    a, b = F.log_softmax(out[a][m], -1), F.log_softmax(out[b][m], -1)
    return dict(kl_per_token=round(F.kl_div(b, a, reduction="batchmean", log_target=True).item(), 6), top1_agree=round((a.argmax(-1) == b.argmax(-1)).float().mean().item(), 4))
print("cpu vs mps", cmp("cpu", "mps")); print("mps nograd vs grad", cmp("mps", "mps_grad"))
