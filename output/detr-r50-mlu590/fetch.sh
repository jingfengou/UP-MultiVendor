set -euo pipefail
cd "$(dirname "$0")"
rev=29901c51d7fe8712168b8d0d64351170bc0f83e0
curl -fL --retry 3 --connect-timeout 15 --max-time 180 -o detr-source.tar.gz "https://codeload.github.com/facebookresearch/detr/tar.gz/$rev"
mkdir official-source
tar -xzf detr-source.tar.gz -C official-source --strip-components=1
curl -fL --retry 3 --connect-timeout 15 --max-time 240 -o torch-cache/hub/checkpoints/resnet50-0676ba61.pth https://download.pytorch.org/models/resnet50-0676ba61.pth
sha256sum torch-cache/hub/checkpoints/resnet50-0676ba61.pth | tee backbone.sha256
grep -q '^0676ba61' backbone.sha256
python3 - <<'PY'
import runpy
from pathlib import Path
fn=runpy.run_path('/root/UP-MultiVendor-main/up/tasks/det/plugins/detr/utils/source_helper.py')['package_digest']
assert fn('official-source')=='d785c08241a4c0d01f4ae647a7f2e2de971896ad8a642e03875f942d046fc580'
print('Official package digest verified')
PY
