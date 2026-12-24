"""Shared helpers for the focus scripts: load a Qwen3 chat model, build prompts (thinking off), greedy answers."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load(name):
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16 if gpu else torch.float32)
    return tok, model.to("cuda" if gpu else "cpu").eval()

def prompt(tok, item):
    msgs = [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["user"]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

@torch.no_grad()
def answer(tok, model, items, max_new_tokens=12):
    enc = tok([prompt(tok, x) for x in items], return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
