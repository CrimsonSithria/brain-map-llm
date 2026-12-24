# Focus mapping (stage 1 of drivers/FOCUS_PLAN.md)

Model: Qwen/Qwen3-4B, thinking off. Runs on Modal. Requirements: `torch transformers accelerate`.

| File | What it does |
|---|---|
| `items.py` | The focus test. Three task families (tally, lookup, track), each item in five forms: clean, three lures inside the data (aside, side question, fake instruction), and flex (the user really changes the request). Splits find / tune / test use different names and lure wordings. |
| `gate.py` | Run 1. Answers every item and scores it. Gate: the untouched model must lose 10 to 60 points to at least one lure type on the find split, or the test is adjusted before any mapping. |
| `flow.py` | Run 2. Activation patching per layer and position group, plus blocking attention to the lure in 4-layer windows. |
| `common.py` | Model loading and prompts. |

Commands (from the repo root):

    python focus/gate.py --model Qwen/Qwen3-4B --split find --out results/focus/gate
    python focus/flow.py --model Qwen/Qwen3-4B --split find --out results/focus/flow

Both append results as they go and resume if restarted. `--limit N` keeps N base items per family for a smoke test.

`results/focus/tiny_check/` holds a pipeline check on Qwen3-0.6B on CPU (12 items, 2 patched pairs). It shows the scripts work; it is not a result.
