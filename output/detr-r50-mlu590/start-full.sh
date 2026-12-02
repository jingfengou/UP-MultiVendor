#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name="up-${PWD##*/}-smoke"
status=$(docker wait "$name")
if [[ "$status" != 0 ]]; then
    tail -45 smoke/console.log
    exit 1
fi
grep -q '4/4' smoke/console.log
grep -q '"bbox.AP":' smoke/console.log
test -s smoke/outputs/reference-aligned/detr_r50/checkpoints/ckpt_best.pth
echo 'Four-card short train, full COCO validation and checkpoint passed'
exec bash launch.sh full
