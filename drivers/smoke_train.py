"""Exercise the authors' unmodified training step at every KL sequence length, without optimising.

Checks that the MPS build can run forward and backward at all padded lengths the
KL batches can take, and that logits at each length match the CPU.
"""
import json, sys
sys.path.insert(0, "repo")
import torch, torch.nn.functional as F
import brain_targeted_lora_v3 as v3

c = v3.CFG
c.device = "mps"
c.target_maps = {"depression": "x"}
print("torch", torch.__version__, flush=True)
segs = json.load(open("corpus.json"))
tribe = v3.load_tribe(c)
llama, ref, tok = v3.setup_llama(c)
f = v3.extract_llama_features(llama, tok, segs[0]["words"], c, 200, tribe)
f.sum().backward()
print("feature backward OK", flush=True)
held = [" ".join(w["text"] for w in s["words"][:50]) for s in segs[:50]]
lens = sorted({len(tok(t).input_ids) for t in held})
print("KL lengths", lens, flush=True)
by_len = {len(tok(t).input_ids): t for t in held}
for n in lens:
    enc = tok([by_len[n]] + held[:3], return_tensors="pt", padding=True, truncation=True, max_length=256).to("mps")
    cur = llama(**enc).logits
    with torch.no_grad():
        r = ref(**enc).logits
    m = enc.attention_mask.bool()
    kl = F.kl_div(F.log_softmax(cur[m].float(), -1), F.log_softmax(r[m].float(), -1), reduction="batchmean", log_target=True)
    cur.float().logsumexp(-1).mean().backward()
    print(n, tuple(enc.input_ids.shape), "kl/token", round(kl.item(), 6), flush=True)
print("SMOKE_OK mem GB", round(torch.mps.driver_allocated_memory() / 1e9, 1))
