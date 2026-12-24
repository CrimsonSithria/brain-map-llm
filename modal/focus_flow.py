"""Modal wrapper for stage 1: gate, flow smoke, full flow (run 3 on; run 2 used the version in commit e96d785). One A10G, no retries.
  modal run --detach modal/focus_flow.py --commit <sha> --tag flow_v3
50 minute limit on the machine and 46 minutes for the whole job, so it stays under $1. Outputs go to the Volume
focus-qwen (/vol/runs/<tag>); summarise them with modal/flow_check.py, copy them with modal/fetch_results.py."""
import pathlib
import modal

MODEL = "Qwen/Qwen3-4B"
LIMIT_S = 46 * 60
ROOT = pathlib.Path(__file__).resolve().parent.parent

vol = modal.Volume.from_name("focus-qwen")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "transformers", "accelerate").env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
if modal.is_local():
    image = image.add_local_dir(str(ROOT / "focus"), "/repo/focus", ignore=["__pycache__"])
app = modal.App("focus-flow", image=image)


@app.function(gpu="A10G", volumes={"/vol": vol}, cpu=2, memory=12288, timeout=50 * 60, max_containers=1, scaledown_window=2, retries=0)
def flow(commit: str, tag: str):
    import json, os, subprocess, sys, threading, time
    OUT = f"/vol/runs/{tag}"; t0 = time.time(); steps = []; os.makedirs(OUT, exist_ok=True)
    def save():
        json.dump(dict(commit=commit, model=MODEL, gpu=gpu, steps=steps, packages=keep, seconds_in_container=round(time.time() - t0)), open(f"{OUT}/run_flow.json", "w"), indent=1); vol.commit()
    def run(name, script, *args):
        t = time.time(); tail = []
        p = subprocess.Popen([sys.executable, "-u", f"focus/{script}", "--model", MODEL, "--split", "find", *args], cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        killer = threading.Timer(max(1, LIMIT_S - (t - t0)), p.kill); killer.start()
        with open(f"{OUT}/{name}.log", "w") as log:
            for line in p.stdout:
                log.write(line); log.flush(); print(line[:300], end="", flush=True); tail = (tail + [line])[-60:]
        code = p.wait(); killer.cancel()
        steps.append(dict(step=name, exit=code, seconds=round(time.time() - t), out_of_time=time.time() - t0 >= LIMIT_S)); save()
        return code == 0, "out of memory" in "".join(tail).lower()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    pk = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = [l for l in pk.splitlines() if l.split("==")[0] in ("torch", "transformers", "accelerate", "tokenizers", "numpy")]
    ok, _ = run("gate", "gate.py", "--batch", "16", "--out", f"{OUT}/gate")
    if ok: ok, _ = run("flow_smoke", "flow.py", "--limit", "2", "--min_drop", "-1", "--out", f"{OUT}/flow_smoke")
    if ok:
        ok, oom = run("flow", "flow.py", "--chunk", "12", "--out", f"{OUT}/flow")
        if oom and not ok: ok, _ = run("flow_chunk6", "flow.py", "--chunk", "6", "--out", f"{OUT}/flow")   # continues from the saved pairs
    return ok, steps


@app.local_entrypoint()
def main(commit: str, tag: str):
    print("RESULT", flow.spawn(commit, tag).get(), flush=True)
