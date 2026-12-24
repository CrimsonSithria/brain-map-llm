# Free CPU step: code, maps and models into the workspace, before any GPU is added.
set -ex
git clone -q https://github.com/leoseak2/Brain_targeted_LoRA_finetuning repo; git -C repo checkout -q 9471a05b014da18b33a4031add00cfca02daa5b5
git clone -q https://github.com/leoseak2/tribev2 tribev2; git -C tribev2 checkout -q 34f52344e5ba96660fac877393e1954e399d3ef3
python cloud/make_corpus.py
python -m venv /tmp/nq; /tmp/nq/bin/pip install -q neuroquery nilearn nibabel pandas scipy
mkdir -p maps/lib maps/nii; printf 'adhd\ndepression\nmemory\nreward\nmanipulation\nanxiety\nmusic\nvision\nlanguage\n' > maps/request.txt
/tmp/nq/bin/python repo/neuroquery_maps.py --cache /tmp/nqc --terms maps/request.txt --out maps/lib --must-include adhd depression memory reward manipulation anxiety music vision language
cp maps/lib/nii/*.nii.gz maps/nii/; for m in adhd depression memory reward manipulation anxiety music; do echo $m > maps/terms_$m.txt; done; cp maps/terms_depression.txt maps/terms.txt
ls maps/nii; echo PREP_OK
