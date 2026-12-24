# DRAFT, not run and on hold. Can the brain-map test be run on Qwen? Written 25 Dec 2026, before any run

TRIBE v2 reads text through the internal signals of Llama 3.2 3B (two layers, one vector per word). Qwen's signals have a
different size and meaning, so they need a translator. Everything after stage 1 depends on that translator being good.

Budget: Modal, $40 in total for all stages (the user's limit). Stage 1 is capped at one A10G for 90 minutes (about $1.50).

## Stage 1: does the translation work?
- Qwen3-4B-Base to Llama 3.2 3B (base, the one TRIBE was built on). Ridge regression per word: Qwen layer to each of the two
  Llama layers. Qwen layer (50, 60, 70, 80, 90% depth or last) and ridge strength are chosen on validation passages only.
- WikiText-2 passages of 200 words: 1,200 to fit, 100 to validate, 100 to test. Second test set: 100 of the 325 synthetic
  passages used for training the brain-map models.
- Compare TRIBE's prediction from real Llama signals with its prediction from translated Qwen signals, after removing the average
  predicted map (otherwise the shared average makes any translator look good).

Pass marks, all on both test sets:
1. Pattern match (correlation over the brain surface, averaged over time) at least 0.70.
2. At least 0.05 better than the same translator given only Qwen's word embeddings, which know the word but not its context.
3. For each of the five maps (ADHD, depression, anxiety, memory, music), how strongly the map shows up over time correlates at
   least 0.70 between real and translated signals.

Also reported, no pass mark: a translator given the wrong passage (floor), and Llama 3.2 3B Instruct without translation.
If any mark is missed, stop and report. Do not loosen the marks. A different Qwen or a non-linear translator is a new plan.

## Stage 2, only if stage 1 passes
ADHD, depression and music maps, three seeds each, trained through the translator with full passages protected, then the round 2
tests. Main risk: the training may learn to fool the translator instead of changing the predicted brain activity. So each model's
map fit is also scored with a second translator fitted on different passages, never used in training. The details, predictions and
cost are fixed in an addition to this plan before stage 2 starts.

Qwen's written reasoning will be collected as description only. It may not show how the answer was really produced.
This is about how language models behave. It is not evidence about people.
