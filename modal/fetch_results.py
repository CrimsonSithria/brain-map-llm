"""Copy a run folder from the Volume focus-qwen into the repo, as a function's return value (CPU only).
  modal run modal/fetch_results.py --src runs/gate --dest results/modal/focus"""
import pathlib
import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
vol = modal.Volume.from_name("focus-qwen")
app = modal.App("focus-fetch")


@app.function(volumes={"/vol": vol}, timeout=120, max_containers=1, scaledown_window=2, retries=0)
def pack(src: str) -> bytes:
    import io, tarfile
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:xz") as t: t.add(f"/vol/{src}", arcname=".")
    return b.getvalue()


@app.local_entrypoint()
def main(src: str, dest: str):
    import io, tarfile
    data = pack.spawn(src).get()
    out = ROOT / dest; out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as t: t.extractall(out, filter="data")
    print(len(data), "bytes;", sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
