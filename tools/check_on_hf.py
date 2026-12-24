"""List every local adapter weight file whose exact bytes (sha256) are on Hugging Face. Deletes them only with --delete."""
import glob, hashlib, os, sys, tarfile
from huggingface_hub import HfApi
H = os.path.expanduser("~")
i = HfApi().model_info("saaaxxx/Llama-3.2-3B-brain-map-loras", files_metadata=True)
remote = {s.lfs.sha256: s.rfilename for s in i.siblings if s.lfs}
print("private", i.private, "weight files on HF:", len(remote))
sha = lambda b: hashlib.sha256(b).hexdigest()
ok, no = [], []
for f in sorted(glob.glob(H + "/brain-lora-repro/out/**/*.safetensors", recursive=True) + glob.glob(H + "/brain-lora-repro/hf_up/**/*.safetensors", recursive=True)):
    if os.path.islink(f): print("LINK", f); continue
    (ok if sha(open(f, "rb").read()) in remote else no).append(f)
t = H + "/Downloads/" + os.environ.get("ARCHIVE", "round1_adapters.tar")
if os.path.exists(t):
    m = [sha(tarfile.open(t).extractfile(x).read()) in remote for x in tarfile.open(t).getmembers() if x.name.endswith(".safetensors")]
    (ok if m and all(m) else no).append(t); print("archive models on HF:", sum(m), "of", len(m))
mb = lambda L: round(sum(map(os.path.getsize, L)) / 1e6)
print("ON HF", len(ok), mb(ok), "MB"); [print("  ", f.replace(H, "~")) for f in ok]
print("NOT ON HF", len(no), mb(no), "MB"); [print("  ", f.replace(H, "~")) for f in no]
if "--delete" in sys.argv:
    for f in ok: os.remove(f)
    print("deleted", len(ok))
