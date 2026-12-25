"""Modal wrapper for the thinking trace with reasoning on (focus/think2.py): smoke test, then the full run. One A10G, no retries.
  modal run --detach modal/focus_think2.py --commit <sha>
110 minute limit on the machine and 108 for the job, so it stays under $2.20. Stops if the smoke test fails or none of
its reasoning finishes. If it runs out of GPU memory it continues once with half the batch and chunk; finished work is
kept. Outputs: Volume focus-qwen, /vol/runs/think2; copy with modal/fetch_results.py."""
import pathlib
import modal

MODEL = "Qwen/Qwen3-4B"
OUT = "/vol/runs/think2"
LIMIT_S = 108 * 60
ROOT = pathlib.Path(__file__).resolve().parent.parent

vol = modal.Volume.from_name("focus-qwen")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "transformers", "accelerate").env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
if modal.is_local():
    image = image.add_local_dir(str(ROOT / "focus"), "/repo/focus", ignore=["__pycache__"])
app = modal.App("focus-think2", image=image)


@app.function(gpu="A10G", volumes={"/vol": vol}, cpu=2, memory=12288, timeout=110 * 60, max_containers=1, scaledown_window=2, retries=0)
def think2(commit: str):
    import json, os, subprocess, sys, threading, time
    t0 = time.time(); steps = []; os.makedirs(OUT, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    pk = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = [l for l in pk.splitlines() if l.split("==")[0] in ("torch", "transformers", "accelerate", "tokenizers", "numpy")]
    def run(name, *args):
        t = time.time(); tail = []
        p = subprocess.Popen([sys.executable, "-u", "focus/think2.py", "--model", MODEL, "--max_new", "1024", *args], cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        killer = threading.Timer(max(1, LIMIT_S - (t - t0)), p.kill); killer.start()
        with open(f"{OUT}/{name}.log", "w") as log:
            for line in p.stdout: log.write(line); log.flush(); print(line[:200].rstrip("\n"), flush=True); tail = (tail + [line])[-60:]
        code = p.wait(); killer.cancel(); steps.append(dict(step=name, exit=code, seconds=round(time.time() - t), out_of_time=time.time() - t0 >= LIMIT_S))
        json.dump(dict(commit=commit, model=MODEL, gpu=gpu, steps=steps, packages=keep, seconds_in_container=round(time.time() - t0)), open(f"{OUT}/run.json", "w"), indent=1); vol.commit()
        return code == 0, "out of memory" in "".join(tail).lower()
    ok, _ = run("smoke", "--limit", "1", "--free", "1", "--free_layers", "0,20", "--out", f"{OUT}/think2_smoke")
    if not ok: return "STOPPED: smoke failed", steps
    gen = json.load(open(f"{OUT}/think2_smoke/summary.json"))["gen"]
    print("SMOKE", json.dumps(gen), flush=True)
    if not any(v["finished"] for v in gen.values()): return "STOPPED: no reasoning finished in the smoke test", gen, steps
    full = ("--replay", "20", "--free", "4", "--out", f"{OUT}/think2")
    ok, oom = run("think2", "--batch", "20", "--chunk", "12", *full)
    if oom and not ok: ok, _ = run("think2_smaller", "--batch", "10", "--chunk", "6", *full)
    return ("done", json.load(open(f"{OUT}/think2/summary.json"))["gen"], steps) if ok else ("FAILED or out of time in the full run, files kept", steps)


@app.local_entrypoint()
def main(commit: str):
    print("RESULT", think2.spawn(commit).get(), flush=True)
