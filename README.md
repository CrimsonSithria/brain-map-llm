# Do brain maps give a language model ADHD-like behaviour?

A reproduction and extension of *Human brain maps shape psychological response profiles in LLMs*
(Seak, Weilnhammer and Dolan, [arXiv 2612.26929](https://arxiv.org/abs/2612.26929), code
[leoseak2/Brain_targeted_LoRA_finetuning](https://github.com/leoseak2/Brain_targeted_LoRA_finetuning)).

The paper trains a small add-on (a LoRA adapter) for Llama-3.2-3B so that a frozen brain model, TRIBE v2, predicts a chosen
brain map from its text. It reports that a "depression" map raises the model's score on a depression questionnaire. Here we
repeat that, then ask whether an ADHD map does anything specific to ADHD, in answers **and** in behaviour.

This is about how a language model behaves. It is not evidence about patients.

## Where things stand (24 December 2026)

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

**Every step in order, including failures: [`docs/STEPS.md`](docs/STEPS.md).** Full numbers and caveats: [`docs/RESULTS.md`](docs/RESULTS.md). How to rerun: [`docs/RECIPES.md`](docs/RECIPES.md).
What broke and what was dropped: [`docs/LAB_NOTES.md`](docs/LAB_NOTES.md).

## What is in here

| Folder | Contents |
|---|---|
| `docs/` | step-by-step record, results, recipes, lab notes, model card |
| `drivers/` | scripts for an Apple-silicon Mac, plus both plans, written before the scores they judge |
| `cloud/` | scripts for one CUDA GPU (used on an 80 GB A100) |
| `results/` | scores, questionnaire transcripts, training curves and logs |
| `maps/` | the brain maps, generated with NeuroQuery |
| `tools/` | check that every local model file is on Hugging Face |

Trained adapters: [saaaxxx/Llama-3.2-3B-brain-map-loras](https://huggingface.co/saaaxxx/Llama-3.2-3B-brain-map-loras) on
Hugging Face (private for now). It has the 9 MacBook models, the 15 from round 1, the 25 from round 2 and one pilot.

Not included: the authors' code and training passages (their licence is MIT with the Commons Clause, so the recipe fetches
both at the exact version used), Llama's own weights, and download caches.
