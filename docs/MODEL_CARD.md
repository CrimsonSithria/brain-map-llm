---
license: llama3.2
base_model: meta-llama/Llama-3.2-3B
library_name: peft
tags: [lora, llama-3, research, brain-encoding]
---

# Llama-3.2-3B brain-map LoRAs

**Built with Llama.** Small LoRA adapters trained so that a frozen brain model (TRIBE v2) predicts a chosen brain map from
Llama's text. They reproduce and extend *Human brain maps shape psychological response profiles in LLMs*
([arXiv 2612.26929](https://arxiv.org/abs/2612.26929)). Code, plans and results:
[CrimsonSithria/brain-map-llm](https://github.com/CrimsonSithria/brain-map-llm) (private for now).

## Read this first
- **`round2/` is the undamaged set.** It was trained with one repair (the text that keeps the model close to the original is
  full passages, not the first 50 words) and matches the original model on ordinary text at full strength.
- **`macbook/` and `round1/` are damaged at full strength.** In the ones we checked, text is fine for about the first 20
  tokens and then falls apart. At half strength or less they are mostly intact.
- They do not have, simulate or diagnose ADHD or depression. In both rounds the ADHD map did nothing specific to ADHD, and
  in `round2/` the depression map no longer raises PHQ-8 answers.
- For research on language models only. Not for clinical use or for talking to people about their health.

## What is here

| Folder | Map |
|---|---|
| `macbook/depression_seed1` to `seed5` | depression |
| `macbook/adhd_seed1` | ADHD |
| `macbook/language_seed1`, `macbook/vision_seed1` | controls; both mostly write gibberish |
| `macbook/scrambled_depression_seed1` | scrambled depression map; training barely fits it |
| `macbook/scrambled_depression_seed1_checkpoints/` | the same model every 100 training steps |
| `round1/adhd_seed1` to `seed5` | ADHD; seed 3 writes gibberish partway through its replies |
| `round1/depression_seed1` to `seed5` | depression |
| `round1/memory_seed1` to `seed5` | memory, the comparison map |
| `round2/adhd_seed1` to `seed5` | ADHD, repaired training |
| `round2/depression_seed1` to `seed5` | depression, repaired training |
| `round2/anxiety_seed1` to `seed5` | anxiety, repaired training |
| `round2/memory_seed1` to `seed5` | memory, repaired training |
| `round2/music_seed1` to `seed5` | music, repaired training |
| `round2/adhd_seed1_weight0.5` | pilot with a ten times stronger pull to the original; barely learns the map |

`macbook/` was trained on a MacBook Pro and the other two on one A100. `round1/` and `round2/` hold the models
behind the results of each round.

LoRA rank 16, alpha 32, on `q_proj`, `v_proj` and `o_proj`; 975 steps on 325 synthetic passages, using the authors' code
and settings (plus the repair above in `round2/`).

## Use
The adapters were trained on base Llama-3.2-3B and tested on Llama-3.2-3B-Instruct.

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "saaaxxx/Llama-3.2-3B-brain-map-loras", subfolder="round2/adhd_seed1")
for m in model.modules():                 # only for macbook/ and round1/: half strength avoids most damage
    if isinstance(getattr(m, "scaling", None), dict):
        for k in m.scaling: m.scaling[k] *= 0.5
```

Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. See
`LICENSE.txt`, `USE_POLICY.md` and `Notice`.
