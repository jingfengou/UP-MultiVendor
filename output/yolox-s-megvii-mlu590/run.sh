#!/usr/bin/env bash
set -euo pipefail
source /torch/venv3/pytorch/bin/activate
stage="$1"
cd "/runup/$stage"
ln -s /dataset coco
python - "$stage" <<'PY'
import sys
from pathlib import Path
import yaml
p=Path('/up-src/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml')
cfg=yaml.safe_load(p.read_text())
cfg['runtime']['platform']='cambricon_mlu'
# The installed CNNL explicitly reports benchmark unsupported.
del cfg['runtime']['dnn']['benchmark']
if sys.argv[1]=='smoke':
    cfg['trainer']['max_iter']=10
Path('yolox-s.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
python -m up train --ng 4 --launch pytorch --config "$PWD/yolox-s.yaml" \
 --display "$([[ "$stage" == smoke ]] && echo 1 || echo 20)" --no_running_config 2>&1 | tee console.log
