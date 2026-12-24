from huggingface_hub import hf_hub_download, HfApi
for r,f in [("meta-llama/Llama-3.2-3B","config.json"),("meta-llama/Llama-3.2-3B-Instruct","config.json"),("facebook/tribev2","config.yaml")]:
    try:
        p=hf_hub_download(r,f); print("OK",r,p)
    except Exception as e: print("NO",r,type(e).__name__,str(e)[:200].replace("\n"," "))
import torch; print(torch.__version__, "mps", torch.backends.mps.is_available())
