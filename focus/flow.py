"""Stage 1, run 2: where in the model does a distraction take hold?
For each pair (clean item, same item with a lure line) it measures p = probability of the full correct answer, then
  restore[g][L]  run the distracted prompt, copy in the clean run's activity after layer L at position group g
  damage[g][L]   run the clean prompt, copy in the distracted run's activity (the reverse)
  block[w]       run the distracted prompt with later tokens unable to look at the lure in layers w..w+3
  block_all      the same in every layer
Groups (everything before the lure is identical in both runs, so it is not patched):
  post = data lines after the lure   tail = closing tag and question, except the last token   last = the last token
Scores are fractions of the lost probability: (p_patched - p_distracted) / (p_clean - p_distracted).
Pairs are patched only if p_clean - p_distracted >= --min_drop. The neutral pairs (a bland added line) are the control for
how often any added line moves the answer. Baselines are saved for every pair.
Resumable: one line per pair in <out>/flow_<split>.jsonl.
  python focus/flow.py --model Qwen/Qwen3-4B --split find --out results/focus/flow [--limit 3] [--chunk 12]"""
import argparse, json, os, time, torch
import items as I, common as C

def spans(tok, clean, dist, answer):
    """Token ids for both prompts with the answer appended, and the position groups in each."""
    pc, pd = C.prompt(tok, clean), C.prompt(tok, dist)
    ans = tok(answer, add_special_tokens=False)["input_ids"]
    c, d = tok(pc, add_special_tokens=False)["input_ids"], tok(pd, add_special_tokens=False)["input_ids"]
    a = 0
    while c[a] == d[a]: a += 1
    b = 0
    while c[-1 - b] == d[-1 - b] and len(c) - b > a: b += 1
    shift = len(d) - len(c); lure = (a, len(d) - b)
    close = len(tok(pd[:pd.rindex("</data>")], add_special_tokens=False)["input_ids"])   # first token of the closing tag, distracted coordinates
    close = max(close, lure[1])
    g = dict(post=list(range(lure[1], close)), tail=list(range(close, len(d) - 1)), last=[len(d) - 1])
    return c + ans, d + ans, len(ans), g, shift, lure

class Patcher:
    """Batched interventions: row r of the batch is patched at layer rows[r]."""
    def __init__(self, model):
        self.layers = model.model.layers; self.model = model; self.job = None; self.mask = None
        for i, l in enumerate(self.layers):
            l.register_forward_hook(lambda m, a, out, i=i: self._out(i, out))
            l.register_forward_pre_hook(lambda m, a, kw, i=i: self._pre(i, a, kw), with_kwargs=True)
    def _out(self, i, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.job == "save": self.saved.append(h[0].detach())
        elif isinstance(self.job, dict):
            for r, L in enumerate(self.job["rows"]):
                if L == i: h[r, self.job["dst"]] = self.job["src"][i][self.job["from"]].to(h.dtype)
        return out
    def _pre(self, i, a, kw):
        if self.mask is None: return None
        rows = [r for r, w in enumerate(self.mask["rows"]) if w[0] <= i < w[1]]
        if not rows: return None
        n = self.mask["n"]; dev = self.model.device; dt = next(self.model.parameters()).dtype
        m = kw.get("attention_mask")
        if m is None or m.dim() != 4:
            m = torch.triu(torch.full((n, n), torch.finfo(dt).min, device=dev, dtype=dt), 1)[None, None].repeat(len(self.mask["rows"]), 1, 1, 1)
        else: m = m.clone()
        lo, hi = self.mask["lure"]
        for r in rows: m[r, :, hi:, lo:hi] = torch.finfo(dt).min
        kw["attention_mask"] = m; return a, kw
    @torch.no_grad()
    def p(self, ids, n_ans, batch=1):
        x = torch.tensor([ids] * batch, device=self.model.device)
        lp = torch.log_softmax(self.model(input_ids=x).logits.float(), -1)
        pos = torch.arange(len(ids) - n_ans - 1, len(ids) - 1, device=x.device)
        return lp[:, pos, x[0, pos + 1]].sum(1).exp().tolist()
    def acts(self, ids, n_ans):
        self.job, self.saved = "save", []; p = self.p(ids, n_ans)[0]; self.job = None; return p, self.saved

def run_pair(P, tok, clean, dist, a):
    c, d, n_ans, g, shift, lure = spans(tok, clean, dist, clean["answer"]); nL = len(P.layers)
    pc, ac = P.acts(c, n_ans); pd, ad = P.acts(d, n_ans)
    r = dict(id=dist["id"], family=dist["family"], cond=dist["cond"], n_lines=dist["n_lines"], p_clean=pc, p_dist=pd, lure_tokens=lure[1] - lure[0],
             groups={k: len(v) for k, v in g.items()})
    diff = [(ad[L][len(d) - n_ans - 1] - ac[L][len(c) - n_ans - 1]).float().cpu() for L in range(nL)]
    if pc - pd < a.min_drop: return r, diff
    den = (pc - pd) or 1e-9; r["restore"], r["damage"] = {}, {}
    for k, pos in g.items():
        if not pos: continue
        cpos = [q - shift for q in pos]; res, dam = [], []
        for s in range(0, nL, a.chunk):
            rows = list(range(s, min(nL, s + a.chunk)))
            P.job = dict(rows=rows, dst=pos, src=ac, **{"from": cpos}); res += P.p(d, n_ans, len(rows))
            P.job = dict(rows=rows, dst=cpos, src=ad, **{"from": pos}); dam += P.p(c, n_ans, len(rows))
        P.job = None
        r["restore"][k] = [round((x - pd) / den, 4) for x in res]; r["damage"][k] = [round((pc - x) / den, 4) for x in dam]
    wins = [(s, s + a.window) for s in range(0, nL, a.stride)] + [(0, nL)]; blk = []
    for s in range(0, len(wins), a.chunk):
        rows = wins[s:s + a.chunk]; P.mask = dict(rows=rows, n=len(d), lure=lure); blk += P.p(d, n_ans, len(rows))
    P.mask = None
    blk = [round((x - pd) / den, 4) for x in blk]; r["block"], r["block_all"], r["block_starts"] = blk[:-1], blk[-1], [w[0] for w in wins[:-1]]
    return r, diff

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--split", default="find")
    ap.add_argument("--out", default="results/focus/flow"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=12)
    ap.add_argument("--min_drop", type=float, default=0.2); ap.add_argument("--window", type=int, default=4); ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); path = f"{a.out}/flow_{a.split}.jsonl"; dpath = f"{a.out}/diff_{a.split}.pt"
    its = I.build(a.split)
    if a.limit: its = [x for x in its if int(x["base"].rsplit("-", 1)[1]) < a.limit]
    clean = {x["base"]: x for x in its if x["cond"] == "clean"}; pairs = [(clean[x["base"]], x) for x in its if x["cond"] in ("neutral", "aside", "side", "fake")]
    seen = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    acc = torch.load(dpath) if os.path.exists(dpath) else {}
    pairs = [p for p in pairs if p[1]["id"] not in seen]; print(f"{len(seen)} done, {len(pairs)} to do", flush=True)
    if pairs:
        tok, model = C.load(a.model); P = Patcher(model); t0 = time.time()
        with open(path, "a") as f:
            for n, (c, d) in enumerate(pairs):
                r, diff = run_pair(P, tok, c, d, a); f.write(json.dumps(r) + "\n"); f.flush()
                e = acc.setdefault(d["cond"], dict(n=0, sum=torch.zeros(len(diff), diff[0].numel()))); e["n"] += 1; e["sum"] += torch.stack(diff)
                if n % 10 == 9 or n == len(pairs) - 1: torch.save(acc, dpath); print(f"{n + 1}/{len(pairs)}  {time.time() - t0:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(path)]; hit = [r for r in rows if "restore" in r]
    print(f"{len(rows)} pairs, {len(hit)} with a drop of at least {a.min_drop}")
    if hit:
        mean = lambda xs: [round(sum(v) / len(v), 3) for v in zip(*xs)]
        s = dict(model=a.model, pairs=len(rows), patched=len(hit), block_all=round(sum(r["block_all"] for r in hit) / len(hit), 3), block=mean([r["block"] for r in hit]), block_starts=hit[0]["block_starts"],
                 restore={k: mean([r["restore"][k] for r in hit if k in r["restore"]]) for k in ("post", "tail", "last")},
                 damage={k: mean([r["damage"][k] for r in hit if k in r["damage"]]) for k in ("post", "tail", "last")})
        json.dump(s, open(f"{a.out}/summary_{a.split}.json", "w"), indent=1); print(json.dumps(s))
