"""Modal wrapper for focus/gate.py (stage 1, run 1). One A10G, 30 minute limit, no retries.
  modal run --detach modal/focus_gate.py --commit <sha>
Outputs go to the Volume focus-qwen (/vol/runs/gate) and are copied to results/modal/focus/.
Local needs: pip install "modal[api-proxy-support]". If the copy fails, use modal/fetch_results.py."""
import pathlib
import modal

APP = "focus-gate"
MODEL = "Qwen/Qwen3-4B"
OUT = "/vol/runs/gate"
ROOT = pathlib.Path(__file__).resolve().parent.parent

vol = modal.Volume.from_name("focus-qwen", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "transformers", "accelerate").env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
if modal.is_local():
    image = image.add_local_dir(str(ROOT / "focus"), "/repo/focus", ignore=["__pycache__"])
app = modal.App(APP, image=image)


@app.function(volumes={"/vol": vol}, cpu=4, memory=4096, timeout=900, max_containers=1, retries=0)
def fetch():
    """Download the model on a cheap CPU machine, so the GPU does not wait for it."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL)
    vol.commit()
    return path.rsplit("/", 1)[-1]


@app.function(gpu="A10G", volumes={"/vol": vol}, cpu=4, memory=16384, timeout=1800, max_containers=1, scaledown_window=2, retries=0)
def gate(commit: str):
    import json, os, subprocess, sys, time
    t0 = time.time(); steps = []
    def run(name, *args):
        t = time.time()
        p = subprocess.run([sys.executable, "-u", "focus/gate.py", "--model", MODEL, *args], cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        os.makedirs(OUT, exist_ok=True); open(f"{OUT}/{name}.log", "w").write(p.stdout)
        print(p.stdout[-3000:], flush=True)
        steps.append(dict(step=name, exit=p.returncode, seconds=round(time.time() - t))); vol.commit()
        return p.returncode == 0
    ok = run("smoke", "--split", "find", "--limit", "2", "--out", f"{OUT}/gate_smoke")
    ok = ok and run("find", "--split", "find", "--batch", "16", "--out", OUT)
    ok = ok and run("tune", "--split", "tune", "--batch", "16", "--out", OUT)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    pk = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = [l for l in pk.splitlines() if l.split("==")[0] in ("torch", "transformers", "accelerate", "tokenizers", "numpy")]
    json.dump(dict(commit=commit, model=MODEL, gpu=gpu, steps=steps, packages=keep, seconds_in_container=round(time.time() - t0)), open(f"{OUT}/run.json", "w"), indent=1)
    vol.commit()
    files = {}
    for d, _, fs in os.walk(OUT):
        for f in fs: files[os.path.relpath(os.path.join(d, f), OUT)] = open(os.path.join(d, f)).read()
    return ok, files


@app.local_entrypoint()
def main(commit: str):
    print("model revision", fetch.spawn().get(), flush=True)
    ok, files = gate.spawn(commit).get()
    dest = ROOT / "results/modal/focus"
    for name, text in files.items():
        p = dest / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    print("finished cleanly" if ok else "STOPPED ON AN ERROR", sorted(files))
