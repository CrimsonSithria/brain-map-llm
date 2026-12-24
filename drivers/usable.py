"""Exit 0 if at least 80% of all PHQ-8 replies in the given runs hold a valid 0-3 score."""
import sys
from pathlib import Path
sys.path.insert(0, "repo")
from psychllm_eval_v3.quick_number_check import load_rows
n = ok = 0
for d in sys.argv[1:]:
    df, _ = load_rows(Path(d) / "transcripts", ["phq8"], "first", 0, 3)
    n += len(df); ok += int((df.kind == "score").sum())
print(f"usable replies: {ok} of {n}")
sys.exit(0 if n and ok / n >= 0.8 else 1)
