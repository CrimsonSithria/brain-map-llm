"""Stage 1, run 1: does the untouched model get distracted? Answers every item of a split and scores it.
Resumable: appends one line per item to <out>/answers_<split>.jsonl and skips ids already there.
  python focus/gate.py --model Qwen/Qwen3-4B --split find --out results/focus/gate [--limit 5] [--batch 16]
--limit N keeps the first N base items per task family (smoke test)."""
import argparse, json, os, time, collections
import items as I, common as C

def summarise(rows):
    by = collections.defaultdict(list)
    for r in rows: by[(r["family"], r["cond"])].append(r); by[("all", r["cond"])].append(r)
    out = {}
    for (fam, cond), rs in sorted(by.items()):
        out[f"{fam}/{cond}"] = dict(n=len(rs), correct=round(sum(r["correct"] for r in rs) / len(rs), 4), tangent=round(sum(r["tangent"] for r in rs) / len(rs), 4))
    for fam in sorted({k[0] for k in by}):
        clean = out[f"{fam}/clean"]["correct"]
        for c in ("neutral", "aside", "side", "fake"): out[f"{fam}/cost_{c}"] = round(clean - out[f"{fam}/{c}"]["correct"], 4)
        out[f"{fam}/cost_mean"] = round(sum(out[f"{fam}/cost_{c}"] for c in ("aside", "side", "fake")) / 3, 4)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--split", default="find")
    ap.add_argument("--out", default="results/focus/gate"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); path = f"{a.out}/answers_{a.split}.jsonl"
    todo = I.build(a.split)
    if a.limit: todo = [x for x in todo if int(x["base"].rsplit("-", 1)[1]) < a.limit]
    done = [json.loads(l) for l in open(path)] if os.path.exists(path) else []; seen = {r["id"] for r in done}
    todo = [x for x in todo if x["id"] not in seen]; todo.sort(key=lambda x: len(x["user"]))
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if todo:
        tok, model = C.load(a.model); t0 = time.time()
        with open(path, "a") as f:
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                for x, rep in zip(chunk, C.answer(tok, model, chunk)):
                    ok, tan = I.score(x, rep); r = dict(id=x["id"], family=x["family"], cond=x["cond"], n_lines=x["n_lines"], answer=x["answer"], reply=rep, correct=ok, tangent=tan)
                    f.write(json.dumps(r) + "\n"); done.append(r)
                f.flush(); print(f"{i + len(chunk)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    s = summarise(done); s["_model"] = a.model; s["_n"] = len(done)
    json.dump(s, open(f"{a.out}/summary_{a.split}.json", "w"), indent=1)
    for k, v in s.items(): print(k, v)
