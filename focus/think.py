"""Thinking trace: which layers does each kind of question depend on?
For each multiple-choice question it reads, at the last position:
  p        probability of the correct letter among A-D (the untouched model)
  lens[L]  the same, read straight after layer L through the model's own output head ("when is the answer readable")
  skip[L]  with layer L switched off (its output replaced by its input)
  attn[L]  with only layer L's attention (looking back at earlier words) switched off
  mlp[L]   with only layer L's feed-forward step (working on the current word) switched off
Resumable: one line per question in <out>/think.jsonl.
  python focus/think.py --model Qwen/Qwen3-4B --out results/focus/think [--limit 3] [--chunk 12]"""
import argparse, json, os, time, torch
import questions as Q, common as C

class Tracer:
    def __init__(self, model, tok):
        self.m = model; self.layers = model.model.layers; self.mode = None; self.rows = []; self.hs = []
        self.letters = [tok(" " + l, add_special_tokens=False)["input_ids"][-1] for l in "ABCD"]
        alt = [tok(l, add_special_tokens=False)["input_ids"][-1] for l in "ABCD"]; self.alt = alt
        for i, l in enumerate(self.layers):
            l.register_forward_hook(lambda mod, a, kw, out, i=i: self._layer(i, a, kw, out), with_kwargs=True)
            l.self_attn.register_forward_hook(lambda mod, a, out, i=i: self._zero(i, out, "attn"))
            l.mlp.register_forward_hook(lambda mod, a, out, i=i: self._zero(i, out, "mlp"))
    def _layer(self, i, a, kw, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.mode == "save": self.hs.append(h[0, -1].detach())
        if self.mode == "skip":
            x = a[0] if a else kw["hidden_states"]
            for r, L in enumerate(self.rows):
                if L == i: h[r] = x[r]
        return out
    def _zero(self, i, out, what):
        if self.mode != what: return out
        h = out[0] if isinstance(out, tuple) else out
        for r, L in enumerate(self.rows):
            if L == i: h[r] = 0
        return out
    def probs(self, logits):
        """p over the four letters; letter tokens with and without a leading space are added together."""
        lg = logits.float(); p = torch.softmax(lg, -1); q = p[..., self.alt] + p[..., self.letters]
        return q / q.sum(-1, keepdim=True)
    @torch.no_grad()
    def run(self, ids, k, chunk):
        x = torch.tensor([ids], device=self.m.device); nL = len(self.layers)
        self.mode, self.hs = "save", []; out = self.m(input_ids=x).logits[0, -1]; self.mode = None
        r = dict(p=self.probs(out)[k].item(), top_is_letter=bool(out.argmax().item() in self.alt + self.letters))
        H = torch.stack(self.hs); r["lens"] = [round(v, 4) for v in self.probs(self.m.lm_head(self.m.model.norm(H)))[:, k].tolist()]
        for mode in ("skip", "attn", "mlp"):
            vals = []
            for s in range(0, nL, chunk):
                self.rows = list(range(s, min(nL, s + chunk))); self.mode = mode
                vals += self.probs(self.m(input_ids=x.repeat(len(self.rows), 1)).logits[:, -1])[:, k].tolist()
            self.mode = None; r[mode] = [round(v, 4) for v in vals]
        return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--out", default="results/focus/think")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); path = f"{a.out}/think.jsonl"
    its = Q.build()
    if a.limit: its = [x for x in its if int(x["id"].split("-")[1]) < a.limit]
    seen = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set(); its = [x for x in its if x["id"] not in seen]
    print(f"{len(seen)} done, {len(its)} to do", flush=True)
    if its:
        tok, model = C.load(a.model); T = Tracer(model, tok); t0 = time.time()
        with open(path, "a") as f:
            for n, x in enumerate(its):
                ids = tok(C.prompt(tok, x), add_special_tokens=False)["input_ids"]
                r = T.run(ids, "ABCD".index(x["answer"]), a.chunk); r.update(id=x["id"], kind=x["kind"], tokens=len(ids)); f.write(json.dumps(r) + "\n"); f.flush()
                if n % 20 == 19: print(f"{n + 1}/{len(its)}  {time.time() - t0:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(path)]; s = {"model": a.model}
    for kind in sorted({r["kind"] for r in rows}):
        R = [r for r in rows if r["kind"] == kind]; ok = [r for r in R if r["p"] > 0.5]
        mean = lambda key, f: [round(sum(f(r, v) for r, v in zip(ok, col)) / len(ok), 3) for col in zip(*[r[key] for r in ok])] if ok else []
        s[kind] = dict(n=len(R), right=len(ok), mean_p=round(sum(r["p"] for r in R) / len(R), 3), lens=mean("lens", lambda r, v: v),
                       **{k: mean(k, lambda r, v: (r["p"] - v) / r["p"]) for k in ("skip", "attn", "mlp")})   # share of the answer lost
    json.dump(s, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(s))
