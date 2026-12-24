"""Modal wrapper for the thinking trace (focus/think.py): smoke test, then all questions. One A10G, no retries.
  modal run --detach modal/focus_think.py --commit <sha>
40 minute limit on the machine and 38 for the job, so it stays under $1. Stops if the smoke test fails or gets no
question right in any kind. Outputs: Volume focus-qwen, /vol/runs/think; copy with modal/fetch_results.py."""
import pathlib
import modal

MODEL = "Qwen/Qwen3-4B"
OUT = "/vol/runs/think"
LIMIT_S = 38 * 60
ROOT = pathlib.Path(__file__).resolve().parent.parent

vol = modal.Volume.from_name("focus-qwen")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "transformers", "accelerate").env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
if modal.is_local():
    image = image.add_local_dir(str(ROOT / "focus"), "/repo/focus", ignore=["__pycache__"])
app = modal.App("focus-think", image=image)


@app.function(gpu="A10G", volumes={"/vol": vol}, cpu=2, memory=12288, timeout=40 * 60, max_containers=1, scaledown_window=2, retries=0)
def think(commit: str):
    import json, os, subprocess, sys, threading, time
    t0 = time.time(); steps = []; os.makedirs(OUT, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    pk = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = [l for l in pk.splitlines() if l.split("==")[0] in ("torch", "transformers", "accelerate", "tokenizers", "numpy")]
    def run(name, *args):
        t = time.time()
        p = subprocess.Popen([sys.executable, "-u", "focus/think.py", "--model", MODEL, *args], cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        killer = threading.Timer(max(1, LIMIT_S - (t - t0)), p.kill); killer.start()
        with open(f"{OUT}/{name}.log", "w") as log:
            for line in p.stdout: log.write(line); log.flush(); print(line[:200], end="" if len(line) <= 200 else "\n", flush=True)
        code = p.wait(); killer.cancel(); steps.append(dict(step=name, exit=code, seconds=round(time.time() - t)))
        json.dump(dict(commit=commit, model=MODEL, gpu=gpu, steps=steps, packages=keep, seconds_in_container=round(time.time() - t0)), open(f"{OUT}/run.json", "w"), indent=1); vol.commit()
        return code == 0
    short = lambda d: {k: (v["n"], v["right"], v["mean_p"]) for k, v in json.load(open(f"{OUT}/{d}/summary.json")).items() if isinstance(v, dict)}
    if not run("smoke", "--limit", "2", "--out", f"{OUT}/think_smoke"): return "STOPPED: smoke failed", steps
    s = short("think_smoke")
    if not any(v[1] for v in s.values()): return "STOPPED: nothing right in the smoke test", s, steps
    ok = run("think", "--chunk", "12", "--out", f"{OUT}/think")
    return "done" if ok else "FAILED in the full run", s, short("think") if ok else None, steps


@app.local_entrypoint()
def main(commit: str):
    print("RESULT", think.spawn(commit).get(), flush=True)
