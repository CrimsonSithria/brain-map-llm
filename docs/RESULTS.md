# Results

"Seed" means one independently trained adapter. Questionnaire scores are per item. "Token probability" scores read the
model's probabilities for each allowed number; "sampled" scores come from 50 written administrations.

## 1. Reproducing the depression result

PHQ-8, sampled, unadapted model 1.950 per item (0 to 3).

| Seed | 1 | 2 | 3 | 4 | 5 | Mean | Paper |
|---|---|---|---|---|---|---|---|
| Change | +0.125 | +0.133 | +0.120 | +0.070 | +0.070 | **+0.104** | +0.133 |

Token probability gives a mean of about +0.136.

Controls:
- Scrambled depression map: -0.012 (95% CI -0.045 to +0.020). A weak control, because training barely fits it (map
  correlation 0.013, against about 0.48 for the real map).
- "Language" map, seed 1: about -0.53, but replies turn to gibberish after the number. Not a fair comparison.
- "Vision" map, seed 1: replies mostly gibberish. Not a fair comparison.

## 2. Round 1: ADHD, depression and memory maps, five seeds each

Plan and predictions: [`drivers/ADHD_PLAN.md`](../drivers/ADHD_PLAN.md). Memory was picked as the comparison by a rule
written before ADHD scoring. All models trained and scored on one A100. Token-probability scores, means over five seeds:

| | Unadapted | ADHD | Depression | Memory |
|---|---|---|---|---|
| ADHD questionnaire, ASRS part A (0 to 4) | 2.47 | 2.69 | 2.64 | 2.44 |
| Depression questionnaire, PHQ-8 (0 to 3) | 1.90 | 2.00 | 2.02 | 1.85 |
| Letter-task (attention) error | 0.15 | 0.36 | 0.35 | 0.24 |
| Picks the smaller, sooner reward | 0.60 | 0.60 | 0.60 | 0.59 |

Loss on ordinary text rose from 3.2 to between 7 and 9 on average after training (lower is better).
Per-seed values: [`results/round1_a100/summary.txt`](../results/round1_a100/summary.txt).

| Prediction | Result | Holm p |
|---|---|---|
| ADHD map raises ASRS more than PHQ-8, compared with the depression map | Not supported | 0.17 |
| More attention errors than unadapted, depression and memory | Not supported (same as depression) | 0.92 |
| More impulsive money choices | Not supported (no change) | 0.92 |

Attention errors were highest in the models that strayed from the allowed answers (rank correlation -0.93 with the
probability on allowed words), so we read them as damage.

Seen afterwards, not predicted: both ADHD and depression maps raised both questionnaires compared with memory
(p up to 0.013, uncorrected).

ADHD seed 3 writes gibberish partway through its replies. Its sampled questionnaires were stopped early (6 of 50 PHQ-8
runs). Leaving it out does not change any conclusion. Its token-probability scores are included above.

## 3. Where the damage comes from

Loss per token on held-out WikiText. Log: [`results/logs/damage_probe.log`](../results/logs/damage_probe.log).
Two adapters, seed 1 of each map, trained on the MacBook with the authors' settings.

| Adapter strength | 0 (none) | 0.25 | 0.5 | 0.75 | 1 (as trained) |
|---|---|---|---|---|---|
| Base Llama, ADHD | 2.96 | 2.97 | 3.18 | 6.52 | 9.35 |
| Base Llama, depression | 2.96 | 2.97 | 4.46 | 9.16 | 10.43 |
| Instruct Llama, ADHD | 3.26 | 3.28 | 3.34 | 4.17 | 6.99 |
| Instruct Llama, depression | 3.26 | 3.27 | 3.37 | 7.29 | 9.42 |

The first 20 or so tokens are almost unharmed; the loss comes after them. The training includes a term that keeps the
model close to the original, but in the authors' code it only sees the first 50 words of 50 passages, so later text is
unprotected. That fits the pattern. Round 2 tests it by protecting full passages.

## 4. How alike are the trained models?

Comparing the weight changes themselves, the five depression seeds point the same way (cosine 0.56 to 0.60). They share
almost nothing with the language, vision or scrambled models (0.08 or less).

## 5. Writing "focus" straight into weights

Qwen3-1.7B, features from the published Qwen-Scope SAEs, written as a bias in layer 18. One model, one layer.

| | Attention error | Sums right |
|---|---|---|
| Unedited | 0.101 | 0.55 |
| "Focus" written in | 0.106 | 0.17 |
| Random edits of the same size | 0.103 to 0.111 | 0.20 to 0.63 |
| Prompted to be focused | 0.110 | |

No better than random. Log: [`results/logs/sae_focus.log`](../results/logs/sae_focus.log).

## 6. Round 2: repaired training, five maps

25 new models: ADHD, depression, anxiety, memory and music, five seeds each. The plan
([`ADHD_PLAN2.md`](../drivers/ADHD_PLAN2.md)) and the [analysis script](../drivers/analyse2.py) were fixed first.
Full output: [`analysis.txt`](../results/round2_a100/analysis.txt).

**The repair works.** Text loss is 3.24 for every new map, the same as the unadapted model (round 1: 7 to 9). The maps are
still learned, a little less well: 0.43 for depression (round 1: 0.48), 0.34 for ADHD (round 1: 0.46). All new models
passed the plan's checks at full strength, so full strength is what is judged.

**None of the three predictions held.** Content scores run from 0 to 1.

| Prediction | Difference (95% interval) | p | Holm p | Result |
|---|---|---|---|---|
| Depression and anxiety maps raise distress answers more than memory and music | +0.002 (-0.001 to +0.004) | 0.12 | 0.25 | Not supported |
| ADHD map raises ADHD answers more than distress answers, against depression and anxiety | +0.001 (-0.002 to +0.004) | 0.39 | 0.39 | Not supported |
| ADHD map makes more letter-task errors than the other four | +0.4 points of error (+0.1 to +0.8) | 0.025 | 0.074 | Not supported after correction |

- Asked in words (often or rarely), the first one came out **backwards**: depression and anxiety maps said "often" to
  distress items less than memory and music did (-0.34 log-odds, p 0.001).
- The letter-task difference is tiny: 15.7% errors for ADHD, 15.2% unadapted. The memory map was at 15.8%.

### Seen afterwards, not predicted
From [`after_the_fact.txt`](../results/round2_a100/after_the_fact.txt), uncorrected.

PHQ-8 change in points per item, scored the paper's way (scale the normal way round, token probabilities):

| Map | Round 1 training | Repaired training |
|---|---|---|
| Depression | +0.117 | -0.003 |
| ADHD | +0.042 | -0.004 |
| Memory | -0.063 | +0.027 |
| Anxiety | not trained | +0.029 |
| Music | not trained | **+0.062** |

- **The depression rise we reproduced from the paper disappears with the repaired training** (difference 0.120, p 0.009),
  although the depression map is learned almost as well.
- Damage is probably not the whole story. Round 1 depression models at quarter strength show no measurable damage and still
  rise by 0.031. Safer reading: the rise depends on how the model is trained, not only on the brain map.
- With the repaired training, music raises PHQ-8 the most. Most of that is a taste for higher numbers: when the scale is
  flipped as well, its content score does not rise.

### Limits
One model family, one training recipe, five seeds. The repaired training holds more text to the original model, so it could
also be holding back a real effect. The unadapted model partly ignores flipped scales, so content scores are a blunt measure.
None of this is evidence about people.

## 7. Mapping distraction in Qwen3-4B (Modal, steps 54–59)

Untouched `Qwen/Qwen3-4B` (thinking off) on an A10G GPU via Modal. After measuring where the brain-map adapters wrote (mostly layers 25 to 28, right before TRIBE v2's layer-27 tap; round 1 ADHD put 70–80% in one layer; see [`docs/explainer.html`](explainer.html)), we tested distraction directly using `focus/items.py`, `focus/gate.py`, and `focus/flow.py`.

Run 3 (`v3`, 800 `find` pairs, fixed tag lookup, bland extra-line `neutral` control added; 1,223 s, about $0.40 estimate):

| Condition (`track`, share correct) | Accuracy | Pairs with drop >= 0.2 | Pairs with rise >= 0.2 |
|---|---:|---:|---:|
| Clean | 0.775 | — | — |
| Bland extra line (`neutral`) | 0.733 | 9 | 7 |
| Wrong value (`aside`) | 0.683 | 18 | 7 |
| Side question (`side`) | 0.683 | 17 | 3 |
| Fake instruction (`fake`) | 0.700 | 29 | 9 |
| Changed request (`flex`) | 0.508 | — | — |

- `lookup` stayed at ceiling (`1.000` clean, `0.975` fake) and `tally` stayed at floor (`0.175` clean without thinking).
- A lure cost only **4 to 5 points** more than a bland extra line, so the 10-point gate set in `drivers/FOCUS_PLAN.md` was **not** met once the control was counted.
- In the 64 broken `track` lure pairs (medians, layers counted from 1): copying clean activity into lines after the lure restored the answer in layers 11 to 21 (peak 0.79 at layer 19); into the question, layers 19 to 23 (peak 0.71 at layer 22); into the last position, 0.55 at layer 23 and 0.98 at layer 24. On `fake`, blocking attention to the lure in layers 19 to 22 alone restored 1.0.
- The 9 broken `neutral` pairs followed nearly the same route, so most of this reflects how the task is solved rather than distraction alone.

Page: [`docs/focus_map.html`](focus_map.html). Raw summaries: `results/modal/focus/flow_v3/`.

### Caveats noted in review
- Some `flex` items in `tally` and `track` share the same answer as `clean`, which inflates reported `flex` accuracy (`0.508`).
- `flow.py` blocks 4-layer overlapping windows (stride 2), though `focus_map.html` draws tooltips labelled by single layers.
- Nothing has been confirmed on the held-out `tune` or `test` splits, and no weights were edited.

## 8. Which layers matter during heavy thinking, with and without written steps (steps 60–63)

200 multiple-choice questions (`focus/questions.py`), 40 each of recall, two-step sums, physics, code tracing, and logic, on `Qwen/Qwen3-4B` via Modal A10G.

| Kind | Snap answers (thinking off, step 61) | Written reasoning first (thinking on, step 63) |
|---|---:|---:|
| Recall | 40 / 40 | 40 / 40 |
| Physics | 37 / 40 | 40 / 40 |
| Logic | 36 / 40 | 40 / 40 |
| Two-step sums | 21 / 40 | 40 / 40 |
| Code tracing | 20 / 40 | 38 / 40 |

- **Snap answers (`focus/think.py`, 359 s, ~$0.12):** Switching off layer 1 or layer 7 removed about three quarters of the answer probability across every kind, recall included. Recall lost almost nothing from any other layer. Sums, physics, code, and logic lost 10 to 70% from single layers between 5 and 24 (attention mattered most at 12–17 and 24–25; feed-forward at 5–13; no single layer 26–36 mattered). Reading out after each layer stayed near chance through layer 24 and jumped to 0.76–0.96 at layer 25.
- **Written reasoning (`focus/think2.py`, 2,431 s, $0.80):** 100 questions replayed with one layer off at a time; 20 generated afresh (`n=20`). On fresh generation, layers 1 and 7 gave 0/20 and layer 2 gave 9/20; every other single layer gave 15 to 20/20 (lowest: layers 14 and 24 at 15, layers 11 and 17 at 16). On replay, outside layers 1, 2, and 7, the model still matched 86 to 97% of its own reasoning tokens.

Page: [`docs/think_map.html`](think_map.html). Raw summaries: `results/modal/focus/think/` and `results/modal/focus/think2/`.

### Caveats noted in review
- `think.py` renormalizes probabilities strictly over `{A, B, C, D}` without saving total letter probability mass, so total output collapse and uniform wrong guesses both look like ~0.25, and early-layer readout averages hide letter-prior bias.
- `think2.py` fresh generation has only `n=20` items and did not save generated text, so hitting the 1,024-token limit before `</think>` is lumped with wrong answers.
- Replay teacher-forces the intact reasoning prefix, so error compounding is suppressed.
- Total Modal bill across steps 54–63: **$1.37** (about $1.55 by wall-clock time).

