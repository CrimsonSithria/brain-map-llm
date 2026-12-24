# Round 2 on the GPU. Restartable. Ends with R2_DONE in r2.log.
sed '/^good()/,$d' cloud/go.sh | sed 's#done/#doneR/#g; s/-lt 24/-lt 14/' > /tmp/head.sh; mkdir -p doneR lock runs/deep; . /tmp/head.sh
if ! /tmp/v/bin/python -c "import torch,transformers,tribev2,torchmetrics,torchvision; assert torch.cuda.is_available()" 2>/dev/null; then
export UV_CACHE_DIR=/tmp/uvc; python -m venv /tmp/v; echo /opt/userenv/.venv/lib/python3.12/site-packages > /tmp/v/lib/python3.12/site-packages/base.pth
uv pip install -q --python /tmp/v/bin/python --no-deps -r cloud/req.txt torchmetrics==1.9.0
uv pip install -q --python /tmp/v/bin/python --no-deps ./tribev2
uv pip install -q --python /tmp/v/bin/python --no-deps torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
fi
/tmp/v/bin/python -c "import torch,transformers,tribev2,torchmetrics,torchvision; print('SETUP_OK',torch.__version__,torch.cuda.is_available())" || { echo SETUP_FAILED; exit 1; }
trl() { step long$3_$1$2 env DEVICE=cuda KLW=$3 $PY cloud/train_long.py $2 out/L$3_$1_seed$2 --terms maps/terms_$1.txt && rm -rf out/L$3_$1_seed$2/adapter_v2_$1/checkpoints; }
dt() { n=$1; shift; step deep_$n $PY cloud/deep_tests.py --out runs/deep "$@"; }
P() { echo out/L$3_$1_seed$2/adapter_v2_$1/final/$1; }
old() { for s in $2; do for m in adhd depression memory; do for w in 0.5 0.25 1; do echo "old_$m$s=out/${m}_seed$s/adapter_v2_$m/final/$m@$w"; done; done; done; }
(dt oldA --base $(old x "1 2 3"); echo OLD_A) &
(sleep 20; trl adhd 1 0.05 && dt pilot05 L0.05_adhd1=$(P adhd 1 0.05)@1) & p1=$!
(sleep 40; trl adhd 1 0.5 && dt pilot5 L0.5_adhd1=$(P adhd 1 0.5)@1) & p2=$!
(sleep 60; dt oldB $(old x "4 5"); echo OLD_B) &
wait $p1 $p2
K=$($PY - <<'E'
import json
g=lambda n: json.load(open(f'runs/deep/{n}.json'))['summary']['text_loss']
print('0.05' if g('L0.05_adhd1@1')<=g('base@1')+0.3 else '0.5')
E
); echo "RECIPE $K"
worker() { for s in 1 2 3 4 5; do for m in adhd depression anxiety memory music; do
  mkdir lock/$K-$m$s 2>/dev/null || continue
  trl $m $s $K && dt L$K-$m$s L${K}_$m$s=$(P $m $s $K)@1 L${K}_$m$s=$(P $m $s $K)@0.5 L${K}_$m$s=$(P $m $s $K)@0.25
done; done; }
rm -rf lock/*; w=""; for i in 1 2 3 4; do worker & w="$w $!"; done; wait $w; wait; echo "R2_DONE $(date)"
