import sys, time; sys.path.insert(0, "repo")
import torch, json
import brain_targeted_lora_v3 as v3
from einops import rearrange
c = v3.CFG; c.device = "mps"
t = v3.load_tribe(c); print("feature_dims", t._model.feature_dims, "dtype", next(t._model.parameters()).dtype)
m, mask, sp = v3.load_target_map("maps/nii/depression.nii.gz"); print("map", m.shape, int(mask.sum()), sp)
seg = json.load(open("corpus.json"))[0]
L, D = t._model.feature_dims["text"]
for i in range(3):
    t0 = time.time(); x = torch.randn(1, L, D, 200, device="mps", dtype=torch.bfloat16, requires_grad=True)
    b = v3.build_tribe_batch(seg, t, c); b.data["text"] = x
    p = rearrange(t._model(b), "b v t -> (b t) v"); l = v3.masked_correlation_loss(p, m, mask); l.backward()
    torch.mps.synchronize(); print("pred", tuple(p.shape), p.dtype, "loss", l.item(), "grad", x.grad.norm().item(), "s", round(time.time()-t0, 2))
