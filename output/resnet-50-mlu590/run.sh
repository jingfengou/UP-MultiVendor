#!/usr/bin/env bash
set -euo pipefail
source /torch/venv3/pytorch/bin/activate
export PYTHONPATH="/runup/packages:/up-src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
cd /up-src
case "$1" in
  setup)
    python -m pip install --no-deps --target /runup/packages easydict==1.14 pycocotools==2.0.11 tensorboardX==2.6.5
    python -m up train --help
    python /runup/prepare.py
    python tools/prepare_training_init.py --config configs/benchmarks/three_vendor/resnet50.yaml --output /runup/resnet50-seed131.pth
    ;;
  probe) python /runup/probe.py ;;
  single|double|full)
    case "$1" in single) cards=1;; double) cards=2;; full) cards=4;; esac
    mkdir -p "/runup/$1"
    cd "/runup/$1"
    python -m up train --config "/runup/$1.yaml" --ng "$cards" --launch pytorch --display 20 2>&1 | tee "/runup/$1/console.log"
    ;;
esac
