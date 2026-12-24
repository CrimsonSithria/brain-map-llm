"""Read-only look at the trained adapters' weights (CPU). For each layer the update is W = scale * B @ A.
Prints: size per layer, how concentrated each update is (share of energy in its top direction),
and the cosine between whole updates of different adapters (computed without forming W)."""
import glob, json, re
import numpy as np, torch
from safetensors.torch import load_file

def load(d):
    s = load_file(glob.glob(d + "/adapter_model.safetensors")[0])
    c = json.load(open(d + "/adapter_config.json"))
    sc = c["lora_alpha"] / c["r"]; out = {}
    for k, v in s.items():
        if "lora_A" in k:
            out[re.sub(r".*layers\.(\d+)\.self_attn\.(\w+)\.lora_A.*", r"\1.\2", k)] = (v.double(), s[k.replace("lora_A", "lora_B")].double() * sc)
    return out

def dot(x, y):  # <Bx Ax, By Ay>_F
    return sum(float(((y[k][1].T @ x[k][1]) * (y[k][0] @ x[k][0].T)).sum()) for k in x)

D = {}
for p in sorted(glob.glob("out/*/adapter_v2_*/final/*/adapter_config.json", recursive=True)):
    n = p.split("/")[1] + ("_scr" if "scrambled" in p else ""); D[n] = load(p.rsplit("/", 1)[0])
names = list(D); nrm = {n: dot(D[n], D[n]) ** .5 for n in names}
print("size", {n: round(nrm[n], 2) for n in names})
print("cosine between whole updates"); print(" " * 16 + " ".join(f"{n[:9]:>9}" for n in names))
for a in names: print(f"{a:16}" + " ".join(f"{dot(D[a], D[b]) / nrm[a] / nrm[b]:9.3f}" for b in names))
for n in names:
    e = {}; top = []
    for k, (A, B) in D[n].items():
        _, Ra = torch.linalg.qr(A.T); _, Rb = torch.linalg.qr(B)
        s = torch.linalg.svdvals(Rb @ Ra.T) ** 2; e.setdefault(int(k.split(".")[0]), 0); e[int(k.split(".")[0])] += float(s.sum()); top.append(float(s[0] / s.sum()))
    tot = sum(e.values()); r = sorted(e, key=e.get, reverse=True)
    mods = {}
    for k in D[n]: mods[k.split(".")[1]] = mods.get(k.split(".")[1], 0) + dot({k: D[n][k]}, {k: D[n][k]}) / tot
    print(n, "| top layers", [(l, round(e[l] / tot, 3)) for l in r[:6]], "| top-direction share", round(float(np.mean(top)), 3), "| by matrix", {m: round(v, 2) for m, v in mods.items()})
