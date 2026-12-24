# Mac setup: authors' code and TRIBE v2 at the commits used, two Python environments, brain maps. Needs git and uv.
# Collected from the separate commands we ran; not yet replayed from scratch as one script.
set -ex
cd "$(dirname "$0")"
[ -d repo ] || git clone https://github.com/leoseak2/Brain_targeted_LoRA_finetuning repo
git -C repo checkout -q 9471a05b014da18b33a4031add00cfca02daa5b5
[ -d tribev2 ] || git clone https://github.com/leoseak2/tribev2 tribev2
git -C tribev2 checkout -q 34f52344e5ba96660fac877393e1954e399d3ef3

uv venv --python 3.12 venv
uv pip install --python venv/bin/python -r requirements-mac.txt
uv pip install --python venv/bin/python --no-deps ./tribev2
uv venv --python 3.12 venv_nq
uv pip install --python venv_nq/bin/python neuroquery nilearn nibabel pandas scipy

T="adhd depression anxiety memory music language vision reward manipulation"
mkdir -p maps/lib maps/nii
printf '%s\n' $T > maps/request.txt
venv_nq/bin/python repo/neuroquery_maps.py --cache maps/nq_cache --terms maps/request.txt --out maps/lib --must-include $T
cp maps/lib/nii/*.nii.gz maps/nii/
for m in $T; do echo $m > maps/terms_$m.txt; done
cp maps/terms_depression.txt maps/terms.txt
echo SETUP_OK
