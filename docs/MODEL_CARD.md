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
- **At full strength these models are damaged.** In the ones we checked, text is fine for about the first 20 tokens and then
  falls apart. Attention-task scores reflect that damage. At half strength or less they are mostly intact.
- They do not have, simulate or diagnose ADHD or depression. In our first round the ADHD map did nothing specific to ADHD.
- For research on language models only. Not for clinical use or for talking to people about their health.

## What is here

| Folder | Map |
|---|---|
| `macbook/depression_seed1` to `seed5` | depression |
| `macbook/adhd_seed1` | ADHD |
| `macbook/language_seed1`, `macbook/vision_seed1` | controls; both mostly write gibberish |
| `macbook/scrambled_depression_seed1` | scrambled depression map; training barely fits it |
| `round1/adhd_seed1` to `seed5` | ADHD; seed 3 writes gibberish partway through its replies |
| `round1/depression_seed1` to `seed5` | depression |
| `round1/memory_seed1` to `seed5` | memory, the comparison map |

`macbook/` was trained on a MacBook Pro and `round1/` on one A100. `round1/` holds the models behind the round 1 results.

LoRA rank 16, alpha 32, on `q_proj`, `v_proj` and `o_proj`; 975 steps on 325 synthetic passages, using the authors' code
and settings.

## Use
The adapters were trained on base Llama-3.2-3B and tested on Llama-3.2-3B-Instruct.

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "saaaxxx/Llama-3.2-3B-brain-map-loras", subfolder="macbook/adhd_seed1")
for m in model.modules():                 # optional: half strength, which avoids most of the damage
    if isinstance(getattr(m, "scaling", None), dict):
        for k in m.scaling: m.scaling[k] *= 0.5
```

Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. See
`LICENSE.txt`, `USE_POLICY.md` and `Notice`.
