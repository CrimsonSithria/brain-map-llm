set -ex
cd "$HOME/brain-lora-repro"
uv venv --python 3.12 venv
uv pip install --python venv/bin/python ./tribev2 transformers==4.57.6 peft==0.19.1 accelerate==1.13.0 tokenizers==0.22.2 safetensors==0.7.0 huggingface_hub==0.36.2 nilearn==0.13.1 nibabel==5.4.2 einops==0.8.2 exca==0.5.25 pandas scipy statsmodels matplotlib
uv venv --python 3.12 venv_nq
uv pip install --python venv_nq/bin/python neuroquery nilearn nibabel pandas scipy
echo SETUP_OK
