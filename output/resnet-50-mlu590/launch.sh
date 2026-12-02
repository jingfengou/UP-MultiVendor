#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$run/../.." && pwd)
stage=${1:?usage: launch.sh probe|single|double|full}
case "$stage" in
 probe|single) cards=1 ;;
 double) cards=2 ;;
 full) cards=4 ;;
 *) exit 2 ;;
esac
devices=(--device /dev/cambricon_ctl)
for ((i=0;i<cards;i++)); do
  devices+=(--device "/dev/cambricon_dev$i" --device "/dev/cambricon_ipcm$i")
done
detach=()
if [[ "$stage" == full ]]; then detach=(-d); fi
exec docker run "${detach[@]}" --network none --shm-size 16g --name "up-r50-mlu590-20261126-$stage-v2" \
  "${devices[@]}" \
  --mount "type=bind,src=$repo,dst=/up-src,readonly" \
  --mount "type=bind,src=$run,dst=/runup" \
  --mount type=bind,src=/root/Datasets/ImageNet2012,dst=/imagenet,readonly \
  zhangqiao-mlu590-classification:1.0 bash /runup/run.sh "$stage"
