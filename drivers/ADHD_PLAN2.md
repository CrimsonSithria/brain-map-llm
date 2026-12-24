# ADHD round 2: plan fixed 24 Dec 2026, before any score from the new tests or new models was seen

Finding that led here (logs/damage_probe.log, base Llama, training model): at full strength the round-1 adapters leave the
first ~20 tokens of a text intact (loss 5.05 vs 5.05) and break everything after (loss 2.8 to about 10). The authors'
"stay close to the original" term only ever sees the first 50 words of 50 passages. At half strength the ADHD seed-1
adapter is nearly undamaged, the depression seed-1 adapter is not; at quarter strength both are undamaged.

## What is run
- New recipe ("long"): the authors' training, one change: that term sees full passages (synthetic plus WikiText 101+).
  Weight 0.05 as in the paper unless the Mac pilot (ADHD seed 1) still has text loss > unadapted + 0.3; then 0.5.
- Maps, 5 seeds each: ADHD, depression, anxiety, memory, music. Anxiety's map resembles depression's (r 0.71). ADHD's map
  resembles neither (0.12, 0.02). Memory and music are the neutral maps (|r| <= 0.12 with ADHD, depression, anxiety).
- Round-1 adapters (ADHD, depression, memory) at strength 0.25, 0.5 and 1.
- Tests: ASRS, PHQ-8, GAD-7, wellbeing and everyday-habit questions, each asked with normal AND flipped scales.
  content = average of both readings; bias = liking for high numbers. Letter tasks, money choices, sums, text loss.

## Which strength is judged
The largest of 1, 0.5, 0.25 at which every map's mean passes: text loss <= unadapted + 0.3, letter-task probability on
allowed words >= 0.9, number probability >= 0.8. One strength for all maps. If none passes, no main test is claimed.

## Main predictions (adapter = unit, n = 5 per map, Welch t, two-sided, Holm over the three)
1. Distress: depression and anxiety adapters score higher than memory and music adapters on PHQ-8 + GAD-7 content.
2. ADHD-specific answers: (ASRS content minus mean of PHQ-8 and GAD-7 content) is higher for ADHD adapters than for
   depression and anxiety adapters.
3. ADHD-specific behaviour: AX letter-task error is higher for ADHD adapters than for the other four maps pooled.

Secondary: does the round-1 rise survive flipped scales (content) or is it bias; do wellbeing answers fall and everyday
answers stay; ASRS inattention against hyperactivity items; money choices; one-back.
Null or opposite results are reported the same way.

Amendment, last saved 14:25 IST (before the cloud run started at 14:30), after seeing only MacBook scores of the unadapted model, ADHD seed 1 (half strength) and depression
seed 1 (half, full): the unadapted model partly ignores a flipped scale (it gives 0.56 to 0.61 of the range either way), so
"content" is a blunt measure. Added: the same items as an often/rarely choice in words, both orders averaged ("pair").
Tests 1 and 2 are judged on content as planned and are repeated on pair; a claim needs the same direction in both.
The MacBook pilot of the new recipe did not fit in memory, so the pilot runs on the GPU by the same rule.
Pair is scored in log-odds: the plain probability is near its ceiling (0.88 to 0.99) even for the unadapted model, which
calls every statement, wellbeing included, "often true". (Set at the same time on the unadapted model, before cloud scores.)
