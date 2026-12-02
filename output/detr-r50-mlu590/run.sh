#!/usr/bin/env bash
set -euo pipefail
source /torch/venv3/pytorch/bin/activate
stage="$1"
cd "/runup/$stage"
python - "$stage" <<'PY'
import sys
from pathlib import Path
import yaml
p=Path('/up-src/configs/benchmarks/reference_aligned/detr_r50.yaml')
cfg=yaml.safe_load(p.read_text())
cfg['runtime']['platform']='cambricon_mlu'
del cfg['runtime']['dnn']['benchmark'] # CNNL SDK does not expose this switch.
if sys.argv[1]=='smoke':
    cfg['trainer']['max_iter']=4
Path('detr-r50.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
python -m up train --ng 4 --launch pytorch --config "$PWD/detr-r50.yaml" \
 --display "$([[ "$stage" == smoke ]] && echo 1 || echo 20)" --no_running_config 2>&1 | tee console.log
