# Lab notes: what broke, what was dropped, what to do differently

## Judgement calls that affect how to read the results
- Both plans were written before the scores they judge. Changes made later are marked as amendments inside the plans.
- The paper counts a reply as usable if its first number is valid. A model that writes "2" and then gibberish passes that
  rule, so read the replies as well as the counts. This is how the language control failed.
- Round 1 dropped most sampled questionnaires for ADHD seed 3 and relied on token probabilities, because a model that
  never stops writing made sampling very slow.
- Every trained model in round 1 was damaged on ordinary text, so its attention scores cannot be read as inattention.
- The unadapted model partly ignores flipped scales. Round 2 therefore also asks each item as a choice between two words,
  in both orders, and needs the two methods to agree.

## Mac
- TRIBE v2 pins torch 2.6, which crashes on Apple GPUs in bfloat16. Torch 2.16 worked with the authors' code unmodified.
- One adapter takes about 9 minutes on an M5 Pro with 48 GB. Fifty sampled questionnaires take much longer than training.
- Low disk stopped one run. The run scripts now check free space.
- Do not run `train_long.py` on a 48 GB Mac. It filled memory and swap and had to be stopped.

## Rented GPU
- Prepare code, maps and model downloads on a free CPU terminal before adding a GPU.
- Put the Python environment and package cache in `/tmp`. The shared workspace disk is slow for small files.
- With 32 GB of system memory, load one model at a time. The scripts use a lock for this.
- An A100 is about as fast per training step as the MacBook. The gain is running three to five jobs at once.
- Round 1 used 8.79 credits. Remove the GPU by hand when a run ends.
- Quadrillion stops a GPU after roughly 15 to 20 idle minutes, and background jobs do not count as activity. Round 2 was
  stopped once this way. A running notebook cell does count, so keep one open that lasts exactly as long as the run.
- `train_long.py` needs about 25 GB of GPU memory, so three fit on an 80 GB card. A fourth fails at once, and a queue that
  marks jobs as taken before they succeed will then skip all of them.
- Pasting long base64 into a web terminal corrupts it. Paste plain text and check the sha1.
