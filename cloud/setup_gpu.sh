set -ex
python -m venv --system-site-packages /tmp/v; /tmp/v/bin/pip install -q --no-deps -r cloud/req.txt; /tmp/v/bin/pip install -q --no-deps ./tribev2
/tmp/v/bin/python -c "import torch,transformers,peft,tribev2;print(torch.__version__,torch.cuda.get_device_name(0),transformers.__version__,peft.__version__)"; echo SETUP_OK
