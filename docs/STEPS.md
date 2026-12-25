# Every step, in order

What was done, why, what came out, and where the evidence is. Dates are 23 and 24 December 2026, India time. Step numbers follow the order they were added. Times come from
file and log timestamps and are rounded. Failures and dropped ideas are included. Commands for rerunning are in
[RECIPES.md](RECIPES.md); numbers and caveats are in [RESULTS.md](RESULTS.md).

## A. Reproduce the depression result (MacBook Pro, M5 Pro, 48 GB)

| # | When | Step | Outcome | Evidence |
|---|---|---|---|---|
| 1 | 23 Dec, 23:45 | Read the paper. Fetched the authors' code and TRIBE v2 at fixed commits, and built two Python environments. | Set up. | `setup.sh`, `results/logs/setup_as_run.sh`, `setup.log` |
| 2 | 23:47 | Built the depression brain map with NeuroQuery and rebuilt the 325 training passages from the paper's supplement. | Matches the format the authors' code expects. | `maps/`, `drivers/make_corpus.py` |
| 3 | 23:47 | Checked access to the Llama 3.2 models, which need Meta's licence accepted on Hugging Face. | Access granted, models downloaded after midnight. | `drivers/check_access.py` |
| 4 | 24 Dec, 00:54 | First training attempt. | **Failed.** TRIBE v2 pins torch 2.6, which crashes on the Mac GPU in this number format. | `seed1_attempt1.log` |
| 5 | 01:10 | Compared the Mac GPU with the CPU. A second attempt also stopped. | Outputs agree closely (top word matches 99%). | `numerics.log`, `seed1_attempt2.log` |
| 6 | 01:17 | Moved to torch 2.16 and ran one training step at every text length. | Works with the authors' code unmodified. | `torch_upgrade.log`, `smoke_train.log` |
| 7 | 01:19 | Trained depression seed 1 (about 9 minutes). | Map fit rose from 0.09 to 0.48. | `results/training/seed1/` |
| 8 | 01:45 | Scoring stopped. | **Disk nearly full**, so the script's own guard stopped the queue. | `seed1.log`, `rest.log` |
| 9 | 02:45 to 04:46 | Restarted with a script that waits for space. Scored seed 1, trained and scored seeds 2 to 5, 50 questionnaires each. | +0.104 per PHQ-8 item on average (paper +0.133). **Reproduced in direction and rough size.** | `resume.log`, `results/seed1` to `seed5` |
| 10 | about 04:50 | Control: a scrambled depression map. | No effect (-0.012), but training barely fitted it, so a weak control. | `results/seed1`, `results/training/seed1` |

## B. Is it specific to depression? Unrelated maps (MacBook)

| # | When | Step | Outcome | Evidence |
|---|---|---|---|---|
| 11 | 05:03 | Trained on a "language" map. | Replies start with a valid number and then turn to gibberish, which the paper's scoring rule does not notice. **Not usable.** | `language.log`, `results/language_seed1` |
| 12 | 06:26 | Replaced the queue: a "vision" map instead. | Gibberish as well. **Not usable.** | `controls.log`, `results/vision_seed1` |

## C. ADHD, round 1: answers and behaviour

| # | When | Step | Outcome | Evidence |
|---|---|---|---|---|
| 13 | 06:51 | Wrote the tests: ADHD questionnaire, a letter task, one-back, now-or-later money choices, sums, text loss. Tuned difficulty on the unadapted model. | First letter task was too easy and two-back too hard, so both were changed. | `drivers/adhd_tests.py`, `adhd_pilot.log`, `adhd_pilot2.log` |
| 14 | 06:55 | Wrote down three predictions before training any ADHD model. | Plan fixed. | `drivers/ADHD_PLAN.md` |
| 15 | 07:50 | The vision comparison was unusable, so set a rule for choosing another one before any ADHD score was seen. | Recorded as an amendment. | same file |
| 16 | 07:41 to 08:36 | Trained and tested one ADHD model on the MacBook. | Kept as a backup, never pooled with the main results. | `adhd2.log`, `results/adhd_seed1` |
| 17 | about 08:00 to 10:56 | Moved to a rented A100 on Quadrillion. Prepared code and downloads without a GPU, then trained and tested 15 models: ADHD, depression, memory, five each. | Memory passed the rule and became the comparison. | `cloud/go.sh`, `results/round1_a100/` |
| 18 | about 10:30 | ADHD seed 3 kept writing gibberish, which made written questionnaires very slow. | Stopped its written questionnaires early (6 of 50 PHQ-8 runs). Main scores do not use them. | `results/round1_a100/adhd_seed3` |
| 19 | 10:56 | Ran the planned analysis. Removed the GPU at 10:58 (8.79 credits used). | **None of the three predictions held.** ADHD and depression models looked alike, and attention errors tracked damage. | `cloud/plan.py`, `results/round1_a100/plan.txt` |

## D. Side probe: write "focus" straight into weights (MacBook)

| # | When | Step | Outcome | Evidence |
|---|---|---|---|---|
| 20 | 07:42 | Compared the trained adapters' weights without running them. | Depression seeds resemble each other (0.56 to 0.60) and not the control maps (0.08 or less). | `drivers/weights_read.py` |
| 21 | 07:47 to 08:11 | Used Qwen's published SAEs to find "focused" and "distracted" features in Qwen3-1.7B, wrote that direction into one layer, and compared it with random edits and a prompt. | **No better than random edits**, and sums got worse. | `drivers/sae_focus.py`, `results/sae_focus.json` |

## E. ADHD, round 2: find the damage, repair it, test again

| # | When | Step | Outcome | Evidence |
|---|---|---|---|---|
| 22 | 14:17 | Measured text loss at five strengths, separating the start of a text from the rest. | Models are intact for about 20 tokens and then break. Half strength or less is mostly fine. | `drivers/damage_probe.py`, `damage_probe.log` |
| 23 | 14:18 | Traced a likely cause: the term that keeps the model close to the original only sees the first 50 words. Wrote a version of the training that protects full passages. | One change to the authors' training. | `drivers/train_long.py` |
| 24 | 14:19 | Tried the new training on the MacBook. | **Failed.** It filled the memory and was stopped. | `long_adhd1.log` |
| 25 | 14:19 to 14:25 | Wrote new tests that ask every questionnaire with the scale both ways round, plus an often/rarely choice in words. Tried them on models we already had. | The unadapted model partly ignores a flipped scale, so the word choice was added. | `drivers/deep_tests.py`, `results/deep_mac` |
| 26 | by 14:25 | Fixed the new plan: five maps, five seeds, three predictions, and a rule for which strength to judge. | Before any score from the main run. | `drivers/ADHD_PLAN2.md` |
| 27 | 14:30 | Added the A100 again. Tested the 15 round 1 models at three strengths and tried two versions of the repaired training. | The version with the paper's own weight was picked by the plan's rule. That one model shows no damage. | `results/round2_a100/` |
| 28 | about 15:03 | Quadrillion stopped the GPU because it counted the background run as idle. | **Interrupted**, nothing finished was lost. Restarted at 15:09; three part-trained models continued from checkpoints. | `results/round2_a100/r2_first_part.log` |
| 29 | 15:29 | The fourth parallel job kept running out of GPU memory and skipping models. | Cut to three at a time and put the skipped models back in the queue. | `cloud/r2.sh` |
| 30 | 15:38 | The GPU was again being counted as idle. | Fixed with a notebook cell that runs exactly as long as the experiment. | [LAB_NOTES.md](LAB_NOTES.md) |
| 31 | 15:09 to 17:33 | Training and testing 25 models, three at a time. | Done at 17:33. All 25 trained and tested, no further failures. | `results/round2_a100/r2.log` |
| 39 | 16:15 | Wrote the round 2 analysis script while the run was still going, tested it on made-up numbers, and pushed it before looking at the new models' combined scores. | Ready. One or two early models had been looked at to check that the run worked. | `drivers/analyse2.py` |
| 40 | 17:37 | Checked every score and model was on the workspace disk, then removed the A100. | GPU gone, 7.61 credits left. | |
| 41 | 17:40 | Packed the models and records on Quadrillion's free CPU, checked the packed models match the originals, and added all scores, logs and training curves here. | 122 tests, 26 models (25 plus one pilot). | `results/round2_a100/` |
| 42 | 17:41 | Ran the planned analysis. | The repair works. **None of the three predictions held.** | `results/round2_a100/analysis.txt` |
| 43 | 17:41 | Looked at two things that were not in the plan: the paper-style PHQ-8 change and how well each map was learned. | The depression rise disappears with the repaired training. | `drivers/after2.py` |

## F. Publishing and clean-up

| # | When | Step | Outcome |
|---|---|---|---|
| 32 | 14:35 | Created this private repo and pushed the plans, scripts, write-up and results. Removed home-folder paths and the computer's name first. | Done |
| 33 | 14:40 to 14:50 | Uploaded 24 trained models to a private [Hugging Face repo](https://huggingface.co/saaaxxx/Llama-3.2-3B-brain-map-loras) with a model card and Meta's licence. The 15 GPU models went through the Mac, with a checksum on arrival. | Done |
| 34 | 14:50 to 15:28 | Deleted the Mac's model files after matching each one's checksum with Hugging Face, then the Llama and Qwen downloads. | Done |
| 35 | 15:45 to 15:50 | Added everything still only on the Mac or Quadrillion: raw scores, transcripts, logs, training curves, maps. Uploaded the scrambled-map checkpoints to Hugging Face. | Done |
| 36 | 15:54 | Wrote this step-by-step record and linked it from the README. | Done |
| 37 | 15:57 | Checked that the Mac's copy of this repo matches GitHub. | Up to date |
| 38 | 15:59 | New working rule: every step is recorded here and pushed as it happens. | In force |
| 44 | 17:41 to 17:46 | Uploaded the 25 round 2 models and the pilot to Hugging Face and updated the model card. All 26 checksums match. Deleted the Mac's copies and the downloaded archive. | Done. Hugging Face now holds 59 weight files. |

## G. After round 2

| # | When | Step | Outcome |
|---|---|---|---|
| 45 | 25 Dec, 01:45 | The user asked about using Qwen instead of Llama and offered $40 of Modal credit. Drafted a plan and a script to test whether Qwen's signals can be translated into the ones TRIBE v2 expects. | **Not run.** This session has no Modal keys, and the user then restated the main goal (step 46). Draft kept: `drivers/QWEN_PLAN.md`, `cloud/qwen_check.py`. |
| 46 | 25 Dec, 01:50 | The user restated the goal: a hyper-focused model made by writing into its weights. Took stock: only one small attempt at that exists (section D). | Proposed making it the main line of work. Waiting for the user's choice. |
| 47 | 25 Dec, 01:55 | Drafted the plan for writing focus into weights: a distraction test, directions taken from the model's own successes and failures, two kinds of edit, pass marks. | Draft, nothing run. `drivers/FOCUS_PLAN.md` |
| 48 | 25 Dec, 02:00 | Measured where the brain-map training wrote into the model, from 10 saved models, and made a visual explainer of the whole project. | Most of the change is in layers 25 to 28. Round 1 ADHD models put 70 to 80% into one layer. `docs/explainer.html` |
| 49 | 25 Dec, 02:00 | The user pointed out that writing focus in blind may not work and that the flow of activations during a task has to be understood first. Added a mapping stage to the plan: record every layer, then test cause by patching. | Plan updated, nothing run. `drivers/FOCUS_PLAN.md` section 2 |
| 50 | 25 Dec, 02:15 | The user asked whether public activation data could save us the mapping. Checked what exists. | No dataset for our task, but public feature dictionaries and tracing tools cover the slow part. Plan switched to Qwen3-4B to use them. `drivers/FOCUS_PLAN.md` |

| 51 | 25 Dec, 02:20 | The user said to start stage one on Qwen3-4B and to download the public sets. Sized the downloads: the Qwen3-4B tracing set alone is 104 GB, all sets together several hundred GB. | Decided to download only what a run needs, onto Modal storage where the runs happen. The cloud work environment was given access to Hugging Face and Neuronpedia for small tests. |
| 52 | 25 Dec, 02:40 | Wrote the focus test and the two stage 1 scripts. | `focus/items.py` (600 items in the find split, 300 tune, 600 test), `focus/gate.py`, `focus/flow.py`, `focus/README.md` |
| 53 | 25 Dec, 03:00 | Checked the scripts end to end on Qwen3-0.6B on CPU (12 base items for the gate, 2 patched pairs for the flow). This is a pipeline check, not a result: the tiny model fails most clean items. | Both run and resume. The fake instruction pulled the tiny model off task in 9 of 12 items. In the 2 patched pairs, blocking attention to the lure in every layer restored the answer fully. `results/focus/tiny_check/` |

| 54 | 25 Dec, 02:53 to 02:56 | Run 1 on Modal (runner thread): the untouched Qwen3-4B (full precision, thinking off) answered the find split (600) and tune split (300). A10G, 89 s of GPU time, about $0.03 to $0.04 by the price list. | Share correct, clean / aside / side question / fake instruction / changed request. All: 0.625 / 0.575 / 0.583 / 0.558 / 0.500. Track: 0.800 / 0.650 / 0.675 / 0.675 / 0.625. Lookup: 1.000 / 1.000 / 1.000 / 0.975 / 0.800. Tally: 0.075 / 0.075 / 0.075 / 0.025 / 0.075. The 10-point gate passes on track only (find 15, 12.5, 12.5 points; tune 10, 5, 20). Lookup is too easy to be distracted from; the model cannot do the tally sums at all without thinking. `results/modal/focus/`, wrapper `modal/focus_gate.py` |
| 55 | 25 Dec, 03:05 | Adjusted the test after run 1, using find and tune only (the test split has not been run). Tally sums made small (2 or 3 crates of 1 to 5). Track items tripled (120 in find) because 40 per cell is thin. Lookup and all lure wordings unchanged; the first 40 track items are the same as before. | `focus/items.py` (v2). Mapping will use the families that pass the gate. |

| 56 | 25 Dec, 02:59 to 03:10 | Run 2 on Modal (runner thread): gate on the v2 items, then the flow script on 600 pairs. A10G, 627 s, $0.21. Finished without errors, but the runner found a bug in `focus/flow.py`: it located the closing data tag in the system prompt, so the "post" group was empty and "tail" covered the data lines after the lure plus the question. The "last" and "block" numbers are not affected. | Gate v2, clean / aside / side / fake / changed request. All: .675 / .615 / .615 / .610 / .465. Track: .775 / .683 / .675 / .683 / .500. Lookup: 1 / 1 / 1 / .975 / .8. Tally still at floor (.05). 69 of 600 pairs lost 0.2 or more of the right answer's probability (64 of them track); 23 pairs moved 0.2 or more the other way, so some of the 69 are chance. In the 69: copying clean activity into the last token restores 0.23 at layer 20, 0.50 at 22, 0.75 at 23, 0.93 at 24. Blocking attention to the lure: best 4-layer window is layers 18 to 21 (0.41); all layers, mean 0.65, median 0.97. Preliminary because of the bug and the missing control. `results/modal/focus/flow_v2_check.json` |
| 57 | 25 Dec, 03:20 | Fixed the bug (search for the last closing tag) and checked on all 800 find pairs that the three position groups are non-empty and line up token for token. Added a control: a bland extra line ("neutral") in the same place as the lure, to measure how often any added line moves the answer. Number answers are now scored on the last number in the reply. | `focus/flow.py`, `focus/items.py` (v3), `focus/gate.py` |

| 58 | 25 Dec, 03:15 to 03:37 | Run 3 on Modal (runner thread): gate and flow with the fixed script and the neutral control, 800 pairs. A10G, 1,223 s, about $0.40 (estimate). No errors; the smoke step patched 24 of 24 pairs. | Track, share correct: clean .775, bland line .733, wrong value .683, side question .683, fake instruction .700, changed request .508. So a lure costs about 4 to 5 points more than any extra line; the 10-point gate is not met once the control is counted. Lookup at ceiling, tally at floor (.175 clean; the model often gives one crate's number unless it writes the sum out). Pairs with a drop of 0.2 or more on track: neutral 9, aside 18, side 17, fake 29 (rises: 7, 7, 3, 9). `results/modal/focus/flow_v3/` |
| 59 | 25 Dec, 03:50 | Read the map from the 64 broken lure pairs on track (medians; layers counted from 1). | Copying clean activity into the data lines after the lure restores the answer in layers 11 to 21 (peak 0.79 at 19); into the question, layers 19 to 23 (peak 0.71 at 22); into the last position, 0.55 at layer 23 and 0.98 at 24, then 1.0. Fake instruction: last position already 0.56 at layer 21, and blocking attention to the lure in layers 19 to 22 alone restores 1.0. The 9 neutral pairs show nearly the same route, so most of it is how the task is done, not distraction as such. Candidate knob: attention in layers 19 to 24. Not yet confirmed on held-out items; nothing edited. Page: `docs/focus_map.html` |

| 60 | 25 Dec, 03:45 | The user found the stage 1 page unclear and asked which layers are active during heavy thinking (engineering, science). Wrote a thinking trace: 200 multiple-choice questions of five kinds (recall, two-step sums, physics, code tracing, logic), and for each one the answer's probability with each layer switched off, with only its attention off, with only its feed-forward step off, and read out after each layer. Checked on Qwen3-0.6B on CPU (15 questions, pipeline check only). | `focus/questions.py`, `focus/think.py`. Run requested from the runner thread. |

| 61 | 25 Dec, 03:50 to 03:57 | Run 4 on Modal (runner thread): thinking trace on 200 questions. A10G, 359 s, about $0.12. No errors. | Right answers: recall 40 of 40, physics 37, logic 36, sums 21, code 20. Layers counted from 1, curves from the questions answered right. Switching off layer 1 or layer 7 removes about three quarters of the answer for every kind, recall included. Recall loses almost nothing from any other layer. Sums, physics, code and logic lose 10 to 70% from single layers between 5 and 24 (physics most at layers 9 and 10). Attention matters most at layers 12 to 17 and 24 to 25; the feed-forward step at layers 5 to 13. No single layer from 26 to 36 matters. Read out after each layer, the answer is at chance through layer 24 and at 0.76 to 0.96 at layer 25. Limits: snap answers with thinking off; one layer at a time; skip curves of the kinds correlate 0.68 to 0.89 with recall (runner's check), so the kinds look alike. `results/modal/focus/think/`, page `docs/think_map.html` |

| 62 | 25 Dec, 05:20 | The user said to continue. Wrote the step-by-step version of the trace: the model reasons out loud first (thinking on); then its finished reasoning is replayed with one layer off at a time to see how much of it the model would still write, and a smaller set is generated afresh with one layer off throughout. Checked on Qwen3-0.6B on CPU (5 questions, pipeline check only). | `focus/think2.py`. Run requested from the runner thread. |

| 63 | 25 Dec, 05:34 to 06:15 | Run 5 on Modal (runner thread): the trace with reasoning on. 200 questions generated, 100 replayed with each layer off, 20 generated afresh with each layer off. A10G, 2,431 s, $0.80. No errors. | With reasoning first: recall 40, physics 40, logic 40, sums 40, code 38 of 40 (snap answers: 40, 37, 36, 21, 20). Fresh generation with one layer off, right out of 20 (layers counted from 1): layer 1 and layer 7 give 0, layer 2 gives 9, every other layer 15 to 20 (lowest: 14 and 24 at 15, 11 and 17 at 16); a gap of 1 or 2 is within noise. Replay: with any layer other than 1, 2 and 7 off, the model would still write 86 to 97% of its own reasoning tokens. So the strong dependence on layers 5 to 24 seen for snap answers is not there when the work is spread over written steps. `results/modal/focus/think2/`, page `docs/think_map.html` updated |

Modal total so far: $1.37 on the bill, about $1.55 by the clock.
