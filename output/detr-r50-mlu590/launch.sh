#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$run/../.." && pwd)
stage="$1"
[[ "$stage" == smoke || "$stage" == full ]]
mkdir "$run/$stage"
devices=(--device /dev/cambricon_ctl)
for i in 0 1 2 3; do
 physical=$((i+4))
 devices+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$i" --device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$i")
done
exec docker run -d --name "up-${run##*/}-$stage" --network none --shm-size 16g "${devices[@]}" \
 --mount "type=bind,src=$repo,dst=/up-src,readonly" \
 --mount "type=bind,src=$run,dst=/runup" \
 --mount "type=bind,src=$repo/outputs/resnet50-mlu590/packages,dst=/up-deps,readonly" \
 --mount type=bind,src=/root/Datasets/COCO2017,dst=/dataset,readonly \
 -e PYTHONPATH=/up-deps:/up-src -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=2 \
 -e DETR_SOURCE=/runup/official-source -e COCO_ROOT=/dataset -e TORCH_HOME=/runup/verified-cache \
 zhangqiao-mlu590-classification:1.0 bash /runup/run.sh "$stage"
