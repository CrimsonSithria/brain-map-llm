# Writing "hyper-focus" into a model's weights. Written 25 Dec 2026, before any run

Status: the user gave the go-ahead for stage 1 (map the flow) on Qwen3-4B on 25 Dec. Stage 1 code is in `focus/`.
Stage 1 as built: lures are of three kinds (an aside with a tempting wrong value, a side question, a fake instruction); the
causal test is activation patching per layer at three position groups plus blocking attention to the lure in 4-layer windows.

Goal (the user's): give a model a working style on demand by editing its weights directly, starting with one that locks onto a
task and does not drift. No brain maps and no TRIBE in this plan.

The first attempt (`sae_focus.py`) failed for reasons this plan fixes: the direction came from sentences *about* focus, not from
the model being focused; the test had no distractions; one layer, one kind of edit.

Model: Qwen3-4B, thinking off (see the public tools in section 2). Budget: Modal, at most $20 of the user's $40, one A10G.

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

## 2. Map the flow first (added at the user's request: understand the activations before writing anything)
For each item in the find set, the model runs three ways: clean, distracted and answered right, distracted and answered wrong.
Activity is recorded at every layer, at four places in the text: the task instruction, the lure, the material after the lure,
and the last position before the answer.
- Watch: at which layer and place the distracted run first departs from the clean run, and at which layer right and wrong runs
  part. Attention from the answer position to the instruction against attention to the lure, per layer and head. Which SAE
  features switch on at the lure and which carry the task.
- Test cause, not just correlation (activation patching): copy the clean run's activity into the distracted run at one layer and
  place at a time and measure how much of the lost accuracy comes back. Do the reverse to see where copying in the distracted
  activity breaks a clean run. The result is a layer-by-place map of where distraction enters, where it is carried and where
  the model either recovers or drifts.
- A layer and place counts as a knob only if patching there restores at least a third of the lost accuracy on held-out items.
If no place reaches that mark, the conclusion is that focus is spread out, and section 3 is not run as written.

### Public tools that replace part of this work (checked 25 Dec 2026)
No public dataset holds activations for our task, because activations depend on the exact text. What is public is the slow part:
- Neuronpedia (neuronpedia.org): feature dictionaries with descriptions, and a browser tracer that draws which features lead to
  an answer for a prompt you type. Free, no compute of ours. Lists Qwen3-4B, Gemma 3 from 270M up, Llama 3.2 1B and others.
- circuit-tracer (open source, from the Anthropic Fellows program): the same tracing on our own prompts in bulk, with ready-made
  transcoders for Gemma 2 2B, Llama 3.2 1B, Gemma 3 (270M to 27B) and Qwen3-4B.
- Gemma Scope 2 (Google DeepMind) and Qwen-Scope (Alibaba): dictionaries for every layer.
So: use Qwen3-4B in place of Qwen3-1.7B (not gated, has both dictionaries and tracer support), look at a handful of items in the
Neuronpedia tracer first, then run tracing and patching on the full item set with circuit-tracer.

## 2b. What to write, taken from that map
Only at the layers the map marks as knobs:
- A: distracted items it got right minus distracted items it got wrong (its own successes against its own failures).
- B: clean items minus the same items with lures.
- C: the SAE features that best separate A's two groups, combined (so the edit can be read in words).
- D: the old sentence-pair direction, for comparison.

## 3. Writing it in (permanent edits, no prompt, no hook at run time)
- Add: a bias along the direction in one to three of the knob layers.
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
