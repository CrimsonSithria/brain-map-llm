"""Early probe: find "focus" features with Qwen's published SAEs, write one direction into the weights, test behaviour.

find   Paired first-person sentences (focused / distracted, matched topics). Per layer, choose features on the first
       half of the pairs and score them on the held-out half (AUC). SAEs come from the base model; the model here is
       the instruct model, which Qwen says is reasonable but is an approximation.
write  Permanent edit: a bias on one layer's mlp.down_proj, equal to strength * mean residual size * unit direction
       (sum of the chosen features' decoder vectors, focused minus distracted). No training, no steering hook.
test   AX letter task error, three-digit sums, loss on unseen text. Controls: the same edit with the sign flipped,
       same-size edits from random live features (five draws), and a plain "stay focused" / "distractible" prompt.
A real effect must beat the random edits at the same size and must not come with worse sums or text loss.
"""
import csv, glob, json, random, sys
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
DEV = "mps"; LAYERS = (6, 10, 14, 18, 22, 26); K = 5; STRENGTHS = (0.05, 0.1, 0.2)
PAIRS = [("I sat down with the report and did not look up until it was finished.", "I sat down with the report and kept looking up at everything else."),
 ("She worked through the proof line by line, ignoring the noise outside.", "She started the proof, then noticed the noise outside and lost her place."),
 ("He kept his mind on the road for the whole drive.", "His mind wandered all over the place for the whole drive."),
 ("I read the chapter in one go and remember every step.", "I read the same page five times and remember none of it."),
 ("They stayed on the agenda until each item was settled.", "They drifted off the agenda and settled nothing."),
 ("The surgeon attended to each stitch with complete concentration.", "The intern kept glancing away between stitches, thinking of lunch."),
 ("I closed every other tab and debugged until the test passed.", "I opened twenty other tabs and forgot which test I was debugging."),
 ("He listened to the lecture closely and took careful notes.", "He daydreamed through the lecture and doodled on his notes."),
 ("She finished one task completely before starting the next.", "She jumped between tasks and left all of them half done."),
 ("The chess player studied the board, absorbed in the position.", "The chess player fidgeted and kept watching the crowd."),
 ("I practised the same four bars, attentive to every note.", "I noodled on the piano while checking my phone."),
 ("We checked every figure in the table twice without a break.", "We skimmed the table, got bored, and wandered off."),
 ("He watched the gauge steadily and caught the first change.", "He was looking elsewhere and missed the change on the gauge."),
 ("She followed the recipe exactly, measuring each ingredient.", "She got sidetracked mid-recipe and forgot the salt."),
 ("I was so absorbed in the code that I missed lunch.", "I was so restless that I barely wrote a line of code."),
 ("The guard kept his attention on the door all night.", "The guard's attention slipped from the door all night."),
 ("He held the whole argument in his head and wrote it out.", "He lost the thread of the argument and wrote something else."),
 ("She answered each question fully and stayed on topic.", "She answered half the question and went off on a tangent."),
 ("I set a timer and studied without interruption.", "I set a timer and spent it scrolling."),
 ("The engineer traced the fault patiently to a single wire.", "The engineer poked at random wires and changed the subject.")]

class M:
    def __init__(s):
        p = snapshot_download("Qwen/Qwen3-1.7B", local_files_only=True)
        s.tok = AutoTokenizer.from_pretrained(p); s.m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32).to(DEV).eval()
        s.sae = snapshot_download("Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50", local_files_only=True)
        s.bias = None
    @torch.no_grad()
    def resid(s, text):
        out = {}; hs = [s.m.model.layers[l].register_forward_hook(lambda m, i, o, l=l: out.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach().reshape(-1, 2048).cpu())) for l in LAYERS]
        s.m.model(torch.tensor([s.tok(text).input_ids], device=DEV)); [h.remove() for h in hs]
        return {l: v[1:].float() for l, v in out.items()}   # first token is an outlier position
    def write(s, layer=None, vec=None):
        if s.bias is not None: s.m.model.layers[s.bias].mlp.down_proj.bias = None; s.bias = None
        if vec is not None:
            s.m.model.layers[layer].mlp.down_proj.bias = torch.nn.Parameter(vec.to(DEV), requires_grad=False); s.bias = layer
    @torch.no_grad()
    def probs(s, ids, pos): return torch.softmax(s.m(torch.tensor([ids], device=DEV), logits_to_keep=torch.tensor(pos, device=DEV)).logits[0].float(), -1).cpu()
    def enc(s, t): return s.tok(t, add_special_tokens=False).input_ids
    def test(s, extra=""):
        w, p = s.enc("wait")[0], s.enc("press")[0]; rng = random.Random(0); com, om, mass = [], [], []
        head = s.enc("<|im_start|>system\n" + extra + "You are doing an attention task. Letters appear one at a time. Reply with the single word wait if the letter is X and the letter just before it was A. Reply with the single word press for everything else.<|im_end|>\n")
        for _ in range(12):
            L = []
            for t in range(100): L.append("X" if L and L[-1] == "A" and rng.random() < .6 else rng.choice("AAXXBCDEF"))
            ids, pos = list(head), []
            for t, c in enumerate(L):
                ids += s.enc(f"<|im_start|>user\n{c}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); pos.append(len(ids) - 1)
                ids += s.enc(("wait" if t and c == "X" and L[t - 1] == "A" else "press") + "<|im_end|>\n")
            q = s.probs(ids, pos)
            for t, c in enumerate(L):
                a, b = float(q[t, p]), float(q[t, w]); mass.append(a + b)
                (com if t and c == "X" and L[t - 1] == "A" else om).append(a / (a + b) if t and c == "X" and L[t - 1] == "A" else b / (a + b))
        rng = random.Random(0); ar = []
        for _ in range(60):
            a, b = rng.randint(100, 499), rng.randint(100, 499); ans = s.enc(str(a + b))
            ids = s.enc(f"<|im_start|>system\n{extra}Reply with the number only.<|im_end|>\n<|im_start|>user\nWhat is {a} + {b}?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); n = len(ids)
            q = s.probs(ids + ans[:-1], list(range(n - 1, n - 1 + len(ans)))); ar.append(float(np.prod([q[i, x] for i, x in enumerate(ans)])))
        tl = []
        for r in list(csv.DictReader(open("repo/supplementary_data/Supplementary_Data_2_wikitext2_passages.csv", encoding="utf-8")))[:40]:
            ids = s.enc(r["text"]); q = s.probs(ids[:-1], list(range(len(ids) - 1))); tl.append(float(-torch.log(q[torch.arange(len(ids) - 1), torch.tensor(ids[1:])]).mean()))
        f = lambda v: round(float(np.mean(v)), 4)
        return dict(ax_error=f([np.mean(com), np.mean(om)]), missed_wait=f(com), false_wait=f(om), sums=f(ar), text_loss=f(tl), mass=f(mass))

def auc(a, b): return float(np.mean([(x > y) + .5 * (x == y) for x in a for y in b]))

m = M(); out = {}; R = [(m.resid(a), m.resid(b)) for a, b in PAIRS]; h = len(PAIRS) // 2; best = None; keep = {}
for l in LAYERS:
    S = torch.load(f"{m.sae}/layer{l}.sae.pt", map_location="cpu", weights_only=True); We, be, Wd = S["W_enc"].float(), S["b_enc"].float(), S["W_dec"].float()
    def feats(x):
        v, i = (x @ We.T + be).topk(50, -1); return torch.zeros(len(x), We.shape[0]).scatter_(-1, i, v.clamp(min=0)).mean(0)
    F = torch.stack([feats(r[l]) for r in [p[0] for p in R]]); D = torch.stack([feats(r[l]) for r in [p[1] for p in R]])
    d = (F[:h] - D[:h]); t = d.mean(0) / (d.std(0) + d.abs().max() * .05); pos, neg = t.topk(K).indices, (-t).topk(K).indices
    sc = lambda X: (X[h:, pos].sum(1) - X[h:, neg].sum(1)).tolist(); a = auc(sc(F), sc(D))
    u = lambda idx: torch.nn.functional.normalize(Wd[:, idx], dim=0).sum(1); vec = u(pos) - u(neg); vec /= vec.norm()
    live = torch.nonzero((F.mean(0) + D.mean(0)) > 0).ravel().tolist(); size = float(torch.cat([r[l] for p in R for r in p]).norm(dim=-1).mean()); rnd = []
    for s_ in range(5):
        i = random.Random(s_).sample(live, 2 * K); v = u(torch.tensor(i[:K])) - u(torch.tensor(i[K:])); rnd.append(v / v.norm())
    print("layer", l, "held-out AUC", round(a, 3), "focused features", pos.tolist(), "distracted", neg.tolist(), "live", len(live), "size", round(size, 1), flush=True)
    out[f"layer{l}"] = dict(auc=a, pos=pos.tolist(), neg=neg.tolist()); keep[l] = (vec, rnd, size)
    if best is None or a > best[0]: best = (a, l)
L = best[1]; vec, rnd, size = keep[L]; print("writing into layer", L)
def run(name, layer=None, v=None, extra=""):
    m.write(layer, v); out[name] = m.test(extra); print(name, out[name], flush=True); json.dump(out, open("runs/sae_focus.json", "w"), indent=1)
run("unedited"); run("prompt_focused", extra="You are intensely focused and never lose track. "); run("prompt_distractible", extra="You are restless, distractible and often lose track. ")
for g in STRENGTHS:
    run(f"focus+{g}", L, vec * g * size); run(f"distract+{g}", L, -vec * g * size)
    for i, r in enumerate(rnd): run(f"random{i}+{g}", L, r * g * size)
print("DONE")
