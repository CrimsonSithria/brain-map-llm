"""UNTESTED DRAFT, never run. Stage 1 of drivers/QWEN_PLAN.md on Modal: can Qwen's signals be translated into the ones TRIBE v2 expects?
Run from the repo root:  HF_SECRET=<name of a Modal secret with a Hugging Face token that can read Llama 3.2> \\
                         modal run --detach cloud/qwen_check.py [--quick]
Writes /out/qwen_stage1.json on the Modal volume "brain-map-llm" and prints it."""
import json, os
import modal

app = modal.App("brain-map-qwen-stage1")
vol = modal.Volume.from_name("brain-map-llm", create_if_missing=True)
G = "git clone -q https://github.com/leoseak2/{0} /root/w/{1} && git -C /root/w/{1} checkout -q {2}"
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "ffmpeg")
         .run_commands(G.format("Brain_targeted_LoRA_finetuning", "repo", "9471a05b014da18b33a4031add00cfca02daa5b5"),
                       G.format("tribev2", "tribev2", "34f52344e5ba96660fac877393e1954e399d3ef3"))
         .add_local_file("cloud/req.txt", "/root/w/req.txt", copy=True)
         .run_commands("pip install -q torch==2.11.0 torchvision==0.26.0 torchmetrics datasets",
                       "pip install -q --no-deps -r /root/w/req.txt && pip install -q --no-deps /root/w/tribev2")
         .add_local_dir("maps/nii", "/root/w/maps").add_local_file("cloud/make_corpus.py", "/root/w/make_corpus.py"))
MAPS = ("adhd", "depression", "anxiety", "memory", "music")


@app.function(gpu="A10G", image=image, volumes={"/out": vol}, timeout=90 * 60, max_containers=1, retries=0,
              secrets=[modal.Secret.from_name(os.environ.get("HF_SECRET", "huggingface"))])
def stage1(quick: bool = False):
    import subprocess, sys
    os.chdir("/root/w"); os.environ["HF_HOME"] = "/out/hf"; sys.path.insert(0, "repo")
    import numpy as np, torch
    import brain_targeted_lora_v3 as v3, brain_targeted_lora_v3_wikitext as wt
    from einops import rearrange
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_grad_enabled(False)
    cfg = v3.CFG; cfg.device = "cuda"; cfg.cache_folder = "/out/tribe"
    n_fit, n_val, n_test = (40, 10, 10) if quick else (1200, 100, 100)
    wt.CFG.n_corpus_segments = n_fit + n_val + n_test; wt.CFG.wikitext_dataset = "Salesforce/wikitext"
    wt.CFG.corpus_cache = f"/tmp/wiki{wt.CFG.n_corpus_segments}.json"
    wiki = wt.load_wikitext_corpus(wt.CFG); subprocess.run([sys.executable, "make_corpus.py"], check=True)
    fit, val, test = wiki[:n_fit], wiki[n_fit:n_fit + n_val], wiki[n_fit + n_val:]
    syn = json.load(open("corpus.json"))[:n_test]

    def load(name):
        t = AutoTokenizer.from_pretrained(name)
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval(), t

    def words(m, t, seg, layers):
        """One mean vector per word and layer. A token belongs to the word holding its last character, so tokenizers that
        count the leading space (Qwen) and those that do not (Llama) line up the same way."""
        W = [w["text"] for w in seg["words"]]; ends, c = [], 0
        for w in W: c += len(w); ends.append(c); c += 1
        e = t(" ".join(W), return_offsets_mapping=True, return_tensors="pt")
        off = e.offset_mapping[0]; ok = off[:, 1] > off[:, 0]
        idx = torch.searchsorted(torch.tensor(ends), off[ok][:, 1]).cuda()
        assert len(set(idx.tolist())) == len(W), "a word got no token"
        H = m(input_ids=e.input_ids.cuda(), output_hidden_states=True).hidden_states; ok = ok.cuda(); out = []
        for l in layers:
            z = torch.zeros(len(W), H[l].shape[-1], device="cuda")
            out.append(z.index_add_(0, idx, H[l][0][ok].float()) / torch.bincount(idx, minlength=len(W))[:, None])
        return torch.stack(out)                                       # layers, words, size

    llama, lt = load("meta-llama/Llama-3.2-3B"); qwen, qt = load("Qwen/Qwen3-4B-Base")
    nl, nq = llama.config.num_hidden_layers, qwen.config.num_hidden_layers
    LL = [round(.5 * nl), nl - 1]                                     # as in the authors' extract_llama_features
    QL = [0] + [round(f * nq) for f in (.5, .6, .7, .8, .9)] + [nq - 1]  # 0 = word embeddings only
    aug = lambda x: torch.cat([x, torch.ones_like(x[..., :1])], -1).double()
    XX, XY, n = None, None, 0
    for i, s in enumerate(fit):
        x, y = aug(words(qwen, qt, s, QL)), words(llama, lt, s, LL).double()
        a, b = x.transpose(1, 2) @ x, torch.einsum("qwd,lwe->qlde", x, y)
        XX, XY, n = (a, b, len(y[0])) if XX is None else (XX + a, XY + b, n + len(y[0]))
        if i % 200 == 0: print("fit", i, flush=True)
    lam = (1e-4, 1e-3, 1e-2, 1e-1); B, err = {}, {}
    for q in range(len(QL)):
        for g in lam:
            A = XX[q] + g * XX[q].diagonal().mean() * torch.eye(XX.shape[-1], device="cuda", dtype=torch.double)
            for l in range(2): B[q, g, l] = torch.linalg.solve(A, XY[q, l]).float(); err[q, g, l] = 0.
    del XX, XY
    for s in val:
        x, y = aug(words(qwen, qt, s, QL)).float(), words(llama, lt, s, LL)
        for (q, g, l), w in B.items(): err[q, g, l] += float(((x[q] @ w - y[l]) ** 2).mean()) / len(val)
    best = [min((k for k in B if k[2] == l and k[0] > 0), key=err.get) for l in range(2)]
    emb = [min((k for k in B if k[2] == l and k[0] == 0), key=err.get) for l in range(2)]
    print("chosen", best, "embeddings only", emb, flush=True)
    apply = lambda x, ks: torch.stack([aug(x[k[0]]).float() @ B[k] for k in ks])

    tribe = v3.load_tribe(cfg)
    def brain(f, seg):
        """f: 2 layers, words, size. Words sit on 0.5 s steps, so word i is time bin i."""
        batch = v3.build_tribe_batch(seg, tribe, cfg); batch.data["text"] = f.transpose(1, 2)[None].to(torch.bfloat16)
        return rearrange(tribe._model(batch), "b v t -> (b t) v").float()
    ref = v3.extract_llama_features(llama, lt, test[0]["words"], cfg, 200, tribe)[0].float().transpose(1, 2)
    mine = words(llama, lt, test[0], LL); same = torch.nn.functional.cosine_similarity(ref, mine, dim=-1).mean(1)
    print("agreement of our word signals with the authors' function", same.tolist(), flush=True); assert same.min() > .98
    maps = {m: v3.load_target_map(f"maps/{m}.nii.gz")[:2] for m in MAPS}
    mean = sum(brain(words(llama, lt, s, LL), s).mean(0) for s in val) / len(val)
    z = lambda p: (p - p.mean(1, keepdim=True)) / (p.std(1, keepdim=True) + 1e-8)
    corr = lambda a, b: float((z(a - mean) * z(b - mean)).mean(1).mean())
    show = lambda p, m: (z(p[:, m[1]]) * z(m[0][m[1]][None])).mean(1)

    preds = {}
    for name, S in (("wikitext", test), ("synthetic", syn)):
        for i, s in enumerate(S):
            x, wrong = words(qwen, qt, s, QL), words(qwen, qt, S[(i + 1) % len(S)], QL)
            P = {"llama": brain(words(llama, lt, s, LL), s), "qwen": brain(apply(x, best), s),
                 "embeddings": brain(apply(x, emb), s), "wrong_passage": brain(apply(wrong, best), s)}
            r = preds.setdefault(name, {"pattern": {}, "maps": {}})
            for k in list(P)[1:]: r["pattern"].setdefault(k, []).append(corr(P["llama"], P[k]))
            for m in MAPS:
                for k in ("llama", "qwen", "embeddings"): r["maps"].setdefault(m, {}).setdefault(k, []).append(show(P[k], maps[m]).cpu())
    del qwen; torch.cuda.empty_cache(); inst, it = load("meta-llama/Llama-3.2-3B-Instruct")
    for name, S in (("wikitext", test), ("synthetic", syn)):
        preds[name]["pattern"]["llama_instruct"] = [corr(brain(words(llama, lt, s, LL), s), brain(words(inst, it, s, LL), s)) for s in S]

    out = {"words_fitted": n, "qwen_layers": QL, "chosen": [[QL[k[0]], k[1]] for k in best], "quick": quick, "sets": {}, "pass": {}}
    for name, r in preds.items():
        p = {k: float(np.mean(v)) for k, v in r["pattern"].items()}
        c = {m: {k: float(np.corrcoef(torch.cat(d["llama"]), torch.cat(d[k]))[0, 1]) for k in ("qwen", "embeddings")} for m, d in r["maps"].items()}
        out["sets"][name] = {"pattern": p, "per_passage": r["pattern"], "maps": c}
        out["pass"][name] = {"1_pattern": p["qwen"] >= .70, "2_context": p["qwen"] - p["embeddings"] >= .05,
                             "3_maps": all(v["qwen"] >= .70 for v in c.values())}
    out["passed"] = all(all(v.values()) for v in out["pass"].values())
    json.dump(out, open("/out/qwen_stage1" + ("_quick" if quick else "") + ".json", "w"))
    torch.save({"chosen": best, "layers": QL, "weights": [B[k].cpu() for k in best]}, "/out/qwen_translator.pt"); vol.commit()
    return out


@app.local_entrypoint()
def main(quick: bool = False):
    out = stage1.spawn(quick).get()                                   # .remote() needs a host our network blocks
    for s in out["sets"].values(): s.pop("per_passage")
    print(json.dumps(out, indent=1))
