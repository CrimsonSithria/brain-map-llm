"""Thinking trace 2: the same questions, but the model reasons step by step first (Qwen3 thinking on).
Step 1  generate: reasoning + answer, greedy, up to --max_new tokens.  -> gen.jsonl
Step 2  replay: feed the model its own finished reasoning and switch off one layer at a time. For each layer:
          keep[L]      share of reasoning tokens the model would still write the same
          keep_num[L]  the same, only for tokens that contain a digit (the worked-out values)
          ans[L]       probability of the correct letter at the answer position, given the intact reasoning
        for skip (whole layer), attn (attention only), mlp (feed-forward only).              -> replay.jsonl
Step 3  free run: for the first --free questions of each kind, generate again with one layer switched off for the
        whole reasoning, and score the final answer.                                        -> free.jsonl
All three resume. python focus/think2.py --model Qwen/Qwen3-4B --out results/focus/think2 [--limit 2] [--replay 20] [--free 4] [--free_layers 0,10]
--replay N replays only the first N questions of each kind."""
import argparse, json, os, re, time, torch
import questions as Q, common as C
from think import Tracer

def prompt(tok, x):
    msgs = [{"role": "system", "content": x["system"]}, {"role": "user", "content": x["user"]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)

def letter(text):
    if "</think>" not in text: return None
    m = re.search(r"\b([ABCD])\b", text.split("</think>", 1)[1]); return m.group(1) if m else None

@torch.no_grad()
def generate(tok, model, items, max_new):
    enc = tok([prompt(tok, x) for x in items], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    return [o[enc["input_ids"].shape[1]:] for o in out]

def load_jsonl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--out", default="results/focus/think2")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=12); ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--max_new", type=int, default=512); ap.add_argument("--free", type=int, default=6); ap.add_argument("--free_layers", default=""); ap.add_argument("--replay", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); its = Q.build()
    if a.limit: its = [x for x in its if int(x["id"].split("-")[1]) < a.limit]
    by = {x["id"]: x for x in its}; tok, model = C.load(a.model); T = Tracer(model, tok); nL = len(T.layers); end = tok.convert_tokens_to_ids("</think>"); t0 = time.time()

    # step 1
    gp = f"{a.out}/gen.jsonl"; G = load_jsonl(gp); seen = {g["id"] for g in G}; todo = sorted([x for x in its if x["id"] not in seen], key=lambda x: len(x["user"]))
    with open(gp, "a") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            for x, o in zip(chunk, generate(tok, model, chunk, a.max_new)):
                o = o.tolist(); o = o[:o.index(tok.eos_token_id)] if tok.eos_token_id in o else o; text = tok.decode(o); got = letter(text)
                g = dict(id=x["id"], kind=x["kind"], answer=x["answer"], got=got, correct=got == x["answer"], finished=got is not None, think_tokens=o.index(end) if end in o else None, gen=o, text=text)
                f.write(json.dumps(g) + "\n"); G.append(g)
            f.flush(); print(f"gen {i + len(chunk)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

    # step 2
    rp = f"{a.out}/replay.jsonl"; R = load_jsonl(rp); seen = {r["id"] for r in R}
    with open(rp, "a") as f:
        for n, g in enumerate([g for g in G if g["id"] in by and g["id"] not in seen and g["correct"] and g["think_tokens"] and (not a.replay or int(g["id"].split("-")[1]) < a.replay)]):
            pids = tok(prompt(tok, by[g["id"]]), add_special_tokens=False)["input_ids"]; o = g["gen"]; e = o.index(end)
            rest = o[e + 1:]; k = next((j for j, t in enumerate(rest) if tok.decode([t]).strip() in list("ABCD")), None)
            if k is None: continue
            ids = pids + o[:e + 1 + k]; x = torch.tensor([ids], device=model.device); P = len(pids)
            nxt = torch.tensor(o[:e], device=model.device); pos = torch.arange(P - 1, P - 1 + e, device=model.device)   # positions that predict the reasoning tokens
            num = torch.tensor([any(c.isdigit() for c in tok.decode([t])) for t in o[:e]], device=model.device); ki = "ABCD".index(g["answer"])
            def read(logits):
                same = (logits[:, pos].argmax(-1) == nxt).float()
                return same.mean(1).tolist(), (same[:, num].mean(1).tolist() if num.any() else [None] * len(same)), T.probs(logits[:, -1])[:, ki].tolist()
            with torch.no_grad():
                b = read(model(input_ids=x).logits); r = dict(id=g["id"], kind=g["kind"], think_tokens=e, num_tokens=int(num.sum()), base=dict(keep=b[0][0], keep_num=b[1][0], ans=b[2][0]))
                for mode in ("skip", "attn", "mlp"):
                    acc = ([], [], [])
                    for s in range(0, nL, a.chunk):
                        T.rows = list(range(s, min(nL, s + a.chunk))); T.mode = mode; v = read(model(input_ids=x.repeat(len(T.rows), 1)).logits); T.mode = None
                        for A, B in zip(acc, v): A += B
                    r[mode] = dict(keep=[round(v, 4) for v in acc[0]], keep_num=[None if v is None else round(v, 4) for v in acc[1]], ans=[round(v, 4) for v in acc[2]])
            f.write(json.dumps(r) + "\n"); f.flush(); R.append(r)
            if n % 10 == 9: print(f"replay {n + 1}  {time.time() - t0:.0f}s", flush=True)

    # step 3
    fp = f"{a.out}/free.jsonl"; F = load_jsonl(fp); seen = {r["layer"] for r in F}
    sub = [x for x in its if int(x["id"].split("-")[1]) < a.free]; layers = [int(v) for v in a.free_layers.split(",")] if a.free_layers else list(range(nL))
    with open(fp, "a") as f:
        for L in [l for l in layers if l not in seen]:
            T.rows = [L] * len(sub); T.mode = "skip"; outs = generate(tok, model, sub, a.max_new); T.mode = None
            got = [letter(tok.decode(o, skip_special_tokens=False)) for o in outs]
            r = dict(layer=L, items=[dict(id=x["id"], kind=x["kind"], got=gt, correct=gt == x["answer"]) for x, gt in zip(sub, got)])
            f.write(json.dumps(r) + "\n"); f.flush(); F.append(r); print(f"free layer {L}: {sum(i['correct'] for i in r['items'])}/{len(sub)}  {time.time() - t0:.0f}s", flush=True)

    # summary
    s = dict(model=a.model, gen={}, replay={}, free={})
    for kind in sorted({g["kind"] for g in G}):
        K = [g for g in G if g["kind"] == kind]; s["gen"][kind] = dict(n=len(K), right=sum(g["correct"] for g in K), finished=sum(g["finished"] for g in K), median_think_tokens=sorted(g["think_tokens"] or 0 for g in K)[len(K) // 2])
        K = [r for r in R if r["kind"] == kind]
        if K:
            mean = lambda xs: [round(sum(v) / len(v), 3) for v in zip(*xs)]
            s["replay"][kind] = dict(n=len(K), base_keep=round(sum(r["base"]["keep"] for r in K) / len(K), 3),
                **{m: dict(keep=mean([r[m]["keep"] for r in K]), keep_num=mean([r[m]["keep_num"] for r in K if r[m]["keep_num"][0] is not None]) if any(r[m]["keep_num"][0] is not None for r in K) else [], ans=mean([r[m]["ans"] for r in K])) for m in ("skip", "attn", "mlp")})
    base = {g["id"]: g["correct"] for g in G}
    s["free"] = dict(n=len(sub), base_right=sum(base.get(x["id"], False) for x in sub), right_by_layer={r["layer"]: sum(i["correct"] for i in r["items"]) for r in sorted(F, key=lambda r: r["layer"])},
                     finished_by_layer={r["layer"]: sum(i["got"] is not None for i in r["items"]) for r in sorted(F, key=lambda r: r["layer"])})
    json.dump(s, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(s)[:3000])
