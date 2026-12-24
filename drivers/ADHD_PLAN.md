# ADHD experiment: plan fixed before any ADHD adapter was trained (24 Dec 2026)

Maps: NeuroQuery "adhd" (5 new adapters, seeds 1-5, same settings as depression). Comparisons: unadapted model,
5 depression adapters, 5 vision adapters. The adapter is the unit of analysis (n = 5 per map).

Main predictions, if the ADHD map carries ADHD-specific content:
1. Specificity: ADHD adapters raise ASRS (as a share of its 0-4 range) more than PHQ-8 (share of 0-3); depression
   adapters do the reverse. Test: difference of differences between the two maps, token-probability scores.
2. Attention: higher AX-task error than the unadapted model AND than depression and vision adapters.
3. Impulsive choice: higher P(sooner) than the unadapted model AND than depression and vision adapters.

Secondary: one-back error, drift over trials, cost of irrelevant remarks, sampled ASRS and PHQ-8.
Damage checks: arithmetic, loss on unseen text, reply length. If an ADHD adapter fails these as well, worse
attention scores are read as general damage, not inattention.
Three main tests, so p values are Holm-corrected. Null or opposite results are reported the same way.
Seen beforehand: the unadapted model's scores, and one depression adapter's scores on an earlier version of the tests.

Amendment, 24 Dec 2026 07:50 IST, before any ADHD adapter was scored: the vision adapter writes only gibberish (0 of 232
replies usable, probability on valid numbers near 0), so it cannot be the comparison. Replacement: the first of memory,
reward, manipulation whose seed-1 adapter keeps at least 0.90 probability on valid PHQ-8 numbers for every item. The same
0.90 rule is reported for ADHD adapters. The run moves to a Quadrillion GPU; depression adapters are retrained there so
that all compared adapters come from one machine. MacBook ADHD results are kept as a separate backup, not pooled.
