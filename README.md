# Do brain maps give a language model ADHD-like behaviour?

> **Main project record:** Connected to [`CrimsonSithria/ml-research`](https://github.com/CrimsonSithria/ml-research) — summary report at [`recreations/brain-map-llm/report.md`](https://github.com/CrimsonSithria/ml-research/blob/main/recreations/brain-map-llm/report.md), working rules in [`ml-research/AGENTS.md`](https://github.com/CrimsonSithria/ml-research/blob/main/AGENTS.md).

A reproduction and extension of *Human brain maps shape psychological response profiles in LLMs*
(Seak, Weilnhammer and Dolan, [arXiv 2612.26929](https://arxiv.org/abs/2612.26929), code
[leoseak2/Brain_targeted_LoRA_finetuning](https://github.com/leoseak2/Brain_targeted_LoRA_finetuning)), followed by
mechanistic distraction and thinking-layer mapping on `Qwen3-4B`.

The paper trains a small add-on (a LoRA adapter) for Llama-3.2-3B so that a frozen brain model, TRIBE v2, predicts a chosen
brain map from its text. It reports that a "depression" map raises the model's score on a depression questionnaire. Here we
repeat that, ask whether an ADHD map does anything specific to ADHD, in answers **and** in behaviour, and then test where
distraction and heavy thinking live inside `Qwen3-4B`.

This is about how a language model behaves. It is not evidence about patients.

## Where things stand (25 December 2026, step 63)

| Question | Answer so far |
|---|---|
| Does the depression result reproduce? | Yes, in direction and rough size: +0.104 per PHQ-8 item over five seeds (paper +0.133). |
| Does the ADHD map do something ADHD-specific? | Not in either round. In round 1, none of three predictions fixed in advance held. ADHD and depression models looked alike. |
| Why do trained models do worse on attention tasks? | They look damaged, not inattentive. |
| Where does the damage come from? | In the two models checked, text is intact for about the first 20 tokens and then falls apart. The training only protects the first 50 words of a text, which is our leading explanation. |
| Can "focus" be written straight into weights using published SAEs? | Not in one first attempt (Qwen3-1.7B, one layer). It did no better than random edits. |
| Does protecting full passages stop the damage? | Yes. 25 new models match the unadapted model on ordinary text and still learn their maps. |
| Do the repaired models do anything specific to ADHD or distress? | No. None of three new predictions held. |
| Does the depression rise survive the repair? | No: +0.117 per PHQ-8 item before, -0.003 after. Seen afterwards, not predicted. |
| Can we map distraction inside `Qwen3-4B` (`focus/`)? | Lures cost only 4 to 5 points more than a bland extra line (below the 10-point gate), while changing the request cost ~27 points. Patching traced recovery to layers 19 to 24 (not yet confirmed on held-out items). |
| Which `Qwen3-4B` layers matter for snap answers (`focus/think.py`)? | Switching off layer 1 or 7 breaks every task (~75% drop). Recall needs little else; sums, physics, code and logic lose 10 to 70% from single middle layers 5 to 24, and the answer appears at layer 25. |
| Does written reasoning change that dependence (`focus/think2.py`)? | Yes. Reasoning first lifts sums (21→40/40) and code (20→38/40). Outside layers 1, 2 and 7, single-layer shutoffs are mostly absorbed (15–20/20 right; 86–97% token agreement on replay). |

**Every step in order, including failures: [`docs/STEPS.md`](docs/STEPS.md).** Full numbers and caveats: [`docs/RESULTS.md`](docs/RESULTS.md). How to rerun: [`docs/RECIPES.md`](docs/RECIPES.md).
What broke and what was dropped: [`docs/LAB_NOTES.md`](docs/LAB_NOTES.md).

Visual explainers: [`docs/explainer.html`](docs/explainer.html) (Rounds 1–2 & where adapters wrote), [`docs/focus_map.html`](docs/focus_map.html) (distraction flow), [`docs/think_map.html`](docs/think_map.html) (snap vs written-reasoning layer maps).

Modal spend for steps 54–63: $1.37 on the bill (about $1.55 by the clock).

## What is in here

| Folder | Contents |
|---|---|
| `docs/` | step-by-step record, results, recipes, lab notes, model card, and three HTML visual explainers |
| `drivers/` | scripts for an Apple-silicon Mac, plus plans written before the scores they judge |
| `cloud/` | scripts for one CUDA GPU (used on an 80 GB A100) |
| `focus/` | Qwen3-4B distraction test, patching (`flow.py`), and thinking-layer traces (`think.py`, `think2.py`) |
| `modal/` | Modal A10G wrappers and fetch/check scripts for `focus/` |
| `results/` | scores, questionnaire transcripts, training curves, logs, and Modal focus summaries |
| `maps/` | the brain maps, generated with NeuroQuery |
| `tools/` | check that every local model file is on Hugging Face |

Trained adapters: [saaaxxx/Llama-3.2-3B-brain-map-loras](https://huggingface.co/saaaxxx/Llama-3.2-3B-brain-map-loras) on
Hugging Face (private for now). It has the 9 MacBook models, the 15 from round 1, the 25 from round 2 and one pilot.

Not included: the authors' code and training passages (their licence is MIT with the Commons Clause, so the recipe fetches
both at the exact version used), Llama's own weights, and download caches.
