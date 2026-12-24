# DRAFT, waiting for the user's go-ahead. Writing "hyper-focus" into a model's weights. Written 25 Dec 2026, before any run

Goal (the user's): give a model a working style on demand by editing its weights directly, starting with one that locks onto a
task and does not drift. No brain maps and no TRIBE in this plan.

The first attempt (`sae_focus.py`) failed for reasons this plan fixes: the direction came from sentences *about* focus, not from
the model being focused; the test had no distractions; one layer, one kind of edit.

Model: Qwen3-1.7B, thinking off (published SAEs for every layer). Budget: Modal, at most $15 of the user's $40, one A10G.

## 1. The focus test (built and frozen before any edit)
Every item has one checkable answer. Three task families, each from several templates: keep a running total over a long list;
pull named fields out of a messy record; follow a multi-step rule over a sequence.
- Clean: the task alone.
- Distracted: the same item with lures inside the material: an interesting aside, a side question, or text that looks like a
  new instruction but is part of the data.
- Flexibility: the user really does change the request part-way. The right answer follows the change. This catches a model that
  has merely become deaf.
Scores: distraction cost = clean accuracy minus distracted accuracy; tangent rate = share of replies that answer the lure;
accuracy late in long items against early. Guards: clean accuracy, flexibility accuracy, three-digit sums, loss on ordinary text.
Templates are split three ways: find (get directions), tune (pick layer and strength), test (touched once, at the end).
Gate: the unedited model must lose 10 to 60 points to distraction on the tune set. If not, difficulty is adjusted on find and
tune only, before any edit is made.

## 2. Finding what to write
From the unedited model on the find set, activity at the last position before the answer, every fourth layer:
- A: distracted items it got right minus distracted items it got wrong (its own successes against its own failures).
- B: clean items minus the same items with lures.
- C: the SAE features that best separate A's two groups, combined (so the edit can be read in words).
- D: the old sentence-pair direction, for comparison.

## 3. Writing it in (permanent edits, no prompt, no hook at run time)
- Add: a bias along the direction in one to three layers.
- Remove: rewrite the layers' output weights so they can no longer write along the "got distracted" direction.
Layer, edit type and strength are picked on the tune set, with the guards as limits.

## 4. Comparisons
Unedited; 20 random directions of the same size at the same layers; a "stay focused" system prompt; a small LoRA fine-tuned on
find-set items with correct answers (what ordinary training can do).

## 5. Pass marks, on the test set, for the single edit picked in step 3
1. Distraction cost at least 30% smaller than unedited (bootstrap 95% interval excludes zero).
2. Better than all 20 random edits.
3. Guards: clean accuracy down by no more than 2 points, flexibility by no more than 5, sums by no more than 2, text loss up by
   no more than 0.05.
All three, or it is reported as not working. The prompt and LoRA comparisons are reported beside it without a pass mark.
Also reported: which direction (A to D) won, and what its SAE features respond to.

## 6. If it passes
Repeat on a larger Qwen and on a second trait, to test the "personality on demand" idea, in a new plan.

This is about how a language model behaves. "Focus" here is a test score, not a clinical term.
