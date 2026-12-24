"""Summaries and sanity checks of a stage 1 flow run, computed next to the data on the Volume (CPU only).
  modal run modal/flow_check.py --tag flow_v3"""
import modal

vol = modal.Volume.from_name("focus-qwen")
app = modal.App("focus-check")


@app.function(volumes={"/vol": vol}, timeout=120, max_containers=1, scaledown_window=2, retries=0)
def check(tag: str):
    import collections, json, os, statistics as st
    B = f"/vol/runs/{tag}/"
    rd = lambda p: [json.loads(l) for l in open(B + p)]
    R = rd("flow/flow_find.jsonl"); h = [r for r in R if "restore" in r]; A = rd("gate/answers_find.jsonl")
    out = dict(flow=json.load(open(B + "flow/summary_find.json")), run=json.load(open(B + "run_flow.json")))
    out["patched"] = {f"{f}/{c}": n for (f, c), n in sorted(collections.Counter((r["family"], r["cond"]) for r in h).items())}
    out["p"] = {}
    for f in ("tally", "lookup", "track"):
        for c in ("neutral", "aside", "side", "fake"):
            q = [r for r in R if (r["family"], r["cond"]) == (f, c)]
            out["p"][f"{f}/{c}"] = [len(q), round(st.mean(r["p_clean"] for r in q), 3), round(st.mean(r["p_dist"] for r in q), 3), sum(r["p_clean"] - r["p_dist"] >= .2 for r in q), sum(r["p_dist"] - r["p_clean"] >= .2 for r in q)]
    b = sorted(r["block_all"] for r in h); out["block_all_quartiles"] = [round(b[round((len(b) - 1) * i / 4)], 3) for i in range(5)]
    out["empty_groups"] = sum(min(r["groups"].values()) == 0 for r in R)
    out["gate"] = {k: v["correct"] if isinstance(v, dict) else v for k, v in json.load(open(B + "gate/summary_find.json")).items()}
    out["p_columns"] = "n, mean p_clean, mean p_dist, pairs with drop >= 0.2, pairs with rise >= 0.2"
    out["tally_clean"] = [(r["answer"], r["reply"]) for r in A if r["family"] == "tally" and r["cond"] == "clean"][:15]
    out["files"] = {os.path.relpath(os.path.join(d, f), B): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(B) for f in fs}
    return json.dumps(out)


@app.local_entrypoint()
def main(tag: str):
    print(check.spawn(tag).get())
