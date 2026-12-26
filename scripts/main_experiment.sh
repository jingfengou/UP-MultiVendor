#!/usr/bin/env bash
# Prepare a benchmark, run its accuracy or timing experiment, or evaluate a checkpoint.
set -euo pipefail

usage() {
  echo 'Usage: main_experiment.sh {install|prepare} TASK | run TASK [accuracy|efficiency] | evaluate TASK CHECKPOINT' >&2
  exit 2
}
[[ $# == 2 || ( $# == 3 && ( $1 == evaluate || $1 == run ) ) ]] || usage
[[ $1 != evaluate || $# == 3 ]] || usage
action=$1
task=$2
mode=accuracy
if [[ $action == run ]]; then
  mode=${3:-accuracy}
  [[ $mode == accuracy || $mode == efficiency ]] || usage
fi
up=$(cd "$(dirname "$0")/.." && pwd -P)
work=${UP_BENCH_ROOT:-"$up/../up-bench"}
mkdir -p "$work"
work=$(cd "$work" && pwd -P)
verify_rev=b056c2a01f0a9a0be87eb46b01dac16a5f6c9e2c
verify="${UP_VERIFY_ROOT:-$work/src/up-model-verify-${verify_rev:0:12}}"
if [[ ${PLATFORM:-} == cambricon_mlu ]]; then
  if [[ -z ${UP_VERIFY_ROOT:-} && -f /root/up-model-verify-main/run.py ]]; then
    verify=/root/up-model-verify-main
  fi
  imagenet="${UP_IMAGENET_ROOT:-${IMAGENET_ROOT:-/root/Datasets/ImageNet2012}}"
  if [[ ! -d "$imagenet" && -z ${UP_IMAGENET_ROOT:-${IMAGENET_ROOT:-}} ]]; then
    imagenet="$work/data/imagenet"
  fi
else
  imagenet="$work/data/imagenet"
fi
export IMAGENET_ROOT="$imagenet" UP_IMAGENET_ROOT="$imagenet"
export COCO_ROOT="${COCO_ROOT:-$work/data/coco}"
export COCO_YOLO_YAML="${COCO_YOLO_YAML:-$COCO_ROOT/coco.yaml}"
export OBJECTS365_WEIGHTS="${OBJECTS365_WEIGHTS:-$work/weights/yolo26s-objv1-150.pt}"
export YOLO26_DETECT_SOURCE="${YOLO26_DETECT_SOURCE:-$work/src/yolo26-det}"
export YOLO26_CLASSIFY_SOURCE="${YOLO26_CLASSIFY_SOURCE:-$work/src/yolo26-cls}"
export DETR_SOURCE="${DETR_SOURCE:-$work/src/detr}" TORCH_HOME="${TORCH_HOME:-$work/torch}"
export DEFAULT_TASKS=cls:det YOLO_AUTOINSTALL=false MPLBACKEND=Agg
cfg="$up/configs/benchmarks/reference_aligned"
case "$task" in
  resnet50)   cfg="$cfg/resnet50_fair_native.yaml" ;;
  yolox-s)    cfg="$up/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml" ;;
  yolo26-det) cfg="$cfg/yolo26s_detect.yaml" ;;
  yolo26-cls) cfg="$cfg/yolo26s_classify.yaml" ;;
  detr)       cfg="$cfg/detr_r50.yaml" ;;
  *) usage ;;
esac
if [[ -n ${UP_BENCH_RECIPE:-} ]]; then cfg=$(realpath -e "$UP_BENCH_RECIPE"); fi

download() {
  local url=$1 path=$2
  if [[ ! -s "$path" ]]; then
    curl --fail --location --retry 3 "$url" -o "$path.part"
    mv "$path.part" "$path"
  fi
}

checkout() {
  local url=$1 rev=$2 dir=$3
  if [[ ! -e "$dir" ]]; then
    local stage
    stage=$(mktemp -d "$work/src/.checkout-XXXXXXXX")
    git clone --no-checkout "$url" "$stage"
    git -C "$stage" checkout --detach "$rev"
    mv "$stage" "$dir"
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$(git -C "$dir" rev-parse "$rev^{commit}")" ]] ||
    { echo "Unexpected source revision in $dir" >&2; exit 1; }
}

install_env() {
  : "${VIRTUAL_ENV:?Activate the task virtual environment first}"
  if [[ $PLATFORM == nvidia ]]; then
    python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
  fi
  local lock="$VIRTUAL_ENV/vendor-torch.txt"
  python -c 'from importlib.metadata import version; print("torch=="+version("torch")); print("torchvision=="+version("torchvision"))' > "$lock"
  python -m pip install -c "$lock" -r "$up/requirements/runtime.txt" 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
  if [[ $task == resnet50 || $task == yolo26-cls ]]; then
    if [[ $PLATFORM != cambricon_mlu || ! -d "$IMAGENET_ROOT/train" || ! -d "$IMAGENET_ROOT/val" ]]; then
      python -m pip install -c "$lock" -r "$up/requirements/imagenet-data.txt"
    fi
  fi
  cd "$up"
  UP_BUILD_PLATFORM=none python -m pip install --no-build-isolation --no-deps -e .
  # These adapters build in-tree kernels; other adapters supply their own ops.
  case "$PLATFORM" in
    nvidia|metax_cuda) UP_BUILD_PLATFORM="$PLATFORM" MAX_JOBS="${MAX_JOBS:-2}" python setup.py build_ext --inplace ;;
  esac
}

prepare() {
  mkdir -p "$work"/{downloads,src,weights,data}
  if [[ $PLATFORM != cambricon_mlu || ! -f "$verify/run.py" ]]; then
    checkout https://github.com/jingfengou/up-model-verify.git "$verify_rev" "$verify"
  fi
  local assets=https://github.com/ultralytics/assets/releases/download
  if [[ $task == yolo26-* ]]; then
    local src rev
    if [[ $task == yolo26-det ]]; then
      src=$YOLO26_DETECT_SOURCE
      rev=557e95b99c24c5b0d4eb5973d5d54a20a799566a
    else
      src=$YOLO26_CLASSIFY_SOURCE
      rev=v8.4.0
    fi
    checkout https://github.com/ultralytics/ultralytics.git "$rev" "$src"
    python -m pip install -c "$VIRTUAL_ENV/vendor-torch.txt" -r "$up/requirements/runtime.txt" \
      -r "$up/requirements/yolo26.txt" -e "$src"
    download "$assets/v8.3.0/yolo11n.pt" "$work/weights/yolo11n.pt"
  fi
  if [[ $task == resnet50 || $task == yolo26-cls ]]; then
    if [[ $PLATFORM == cambricon_mlu && -d "$IMAGENET_ROOT/train" && -d "$IMAGENET_ROOT/val" ]] &&
       { [[ $task == yolo26-cls ]] || [[ -s "$IMAGENET_ROOT/meta/train.txt" && -s "$IMAGENET_ROOT/meta/val.txt" ]]; }; then
      echo "Using local ImageNet: $IMAGENET_ROOT"
      return
    fi
    hf download ILSVRC/imagenet-1k --repo-type dataset --revision 49e2ee26f3810fb5a7536bbf732a7b07389a47b5 \
      --include 'data/train-*.parquet' --include 'data/validation-*.parquet' --local-dir "$work/downloads/ilsvrc"
    python "$up/scripts/prepare_imagenet.py" "$work/downloads/ilsvrc/data" "$IMAGENET_ROOT"
    return
  fi
  local bucket=https://s3.amazonaws.com/images.cocodataset.org split
  mkdir -p "$COCO_ROOT/images"
  for split in train2017 val2017; do
    download "$bucket/zips/$split.zip" "$work/downloads/$split.zip"
    unzip -nq "$work/downloads/$split.zip" -d "$COCO_ROOT/images"
    if [[ ! -e "$COCO_ROOT/$split" ]]; then ln -s "images/$split" "$COCO_ROOT/$split"; fi
  done
  download "$bucket/annotations/annotations_trainval2017.zip" "$work/downloads/annotations.zip"
  unzip -nq "$work/downloads/annotations.zip" -d "$COCO_ROOT"
  if [[ $task == yolo26-det ]]; then
    download "$assets/v0.0.0/coco2017labels-segments.zip" "$work/downloads/labels.zip"
    unzip -nq "$work/downloads/labels.zip" 'coco/labels/*' coco/train2017.txt coco/val2017.txt -d "$work/data"
    test -s "$COCO_ROOT/val2017.txt"
    python - "$YOLO26_DETECT_SOURCE/ultralytics/cfg/datasets/coco.yaml" <<'PY'
import os, sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
cfg["path"] = os.environ["COCO_ROOT"]
cfg.pop("download", None)
Path(os.environ["COCO_YOLO_YAML"]).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
    download "$assets/v8.4.0/yolo26s-objv1-150.pt" "$OBJECTS365_WEIGHTS"
    echo "9d879c1bf2f79703d0b6175220fb113c6d8b700d61d30fcf4e37a664911933f0  $OBJECTS365_WEIGHTS" | sha256sum -c -
    download 'https://raw.githubusercontent.com/jingfengou/up-model-verify/269730f7a67c1ae97e188d352e565e4c639f325b/verification/score_coco.py' "$work/src/score_coco.py"
    echo "481589f9a688856fffb8164a01a5fbd3044291c00c19bf4d68c78208b839f31f  $work/src/score_coco.py" | sha256sum -c -
  elif [[ $task == detr ]]; then
    checkout https://github.com/facebookresearch/detr.git 29901c51d7fe8712168b8d0d64351170bc0f83e0 "$DETR_SOURCE"
    python -c 'from torchvision.models import ResNet50_Weights as W; W.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
  fi
}

: "${PLATFORM:?Set PLATFORM to the registered UP runtime platform name}"
# The same name is also a single directory under runs/.
case "$PLATFORM" in
  .|..|*/*) echo 'PLATFORM must be a single directory name' >&2; exit 2 ;;
esac
case "$action" in
  install) install_env; exit ;;
  prepare) exec 9>"$work/.prepare.lock"; flock 9; prepare; exit ;;
  run) ;;
  evaluate) best=$(realpath "$3"); test -s "$best" ;;
  *) usage ;;
esac
mkdir -p "$work/runs/$PLATFORM"
run=$(mktemp -d "$work/runs/$PLATFORM/$task-XXXXXXXX")
echo "Run directory: $run"
cd "$run"
export UP_FAIR_OUTPUT_ROOT="$run/outputs" YOLO_CONFIG_DIR="$run/yolo-settings"
if [[ $task == yolox-s ]]; then ln -s "$COCO_ROOT" coco; fi
if [[ $task == yolo26-* ]]; then ln -s "$work/weights/yolo11n.pt" .; fi
if [[ $task == yolo26-cls ]]; then export CUBLAS_WORKSPACE_CONFIG=:4096:8; fi
if ! git -c safe.directory="$up" -C "$up" rev-parse HEAD > up-commit.txt 2>/dev/null; then
  if [[ $PLATFORM != cambricon_mlu ]]; then
    echo "Could not record the UP Git revision" >&2
    exit 1
  fi
  printf '%s\n' 'unavailable (source directory without Git metadata)' > up-commit.txt
fi
if [[ $PLATFORM == cambricon_mlu ]]; then
  export PYTHONPATH="$up${PYTHONPATH:+:$PYTHONPATH}"
  python - "$cfg" "$run/recipe-platform.yaml" <<'PY_CONFIG'
import sys
from pathlib import Path
import yaml

source, dest = map(Path, sys.argv[1:])
recipe = yaml.safe_load(source.read_text())
runtime = recipe["runtime"]
runtime["platform"] = "cambricon_mlu"
runtime.get("dnn", {}).pop("benchmark", None)
dest.write_text(yaml.safe_dump(recipe, sort_keys=False))
PY_CONFIG
  cfg="$run/recipe-platform.yaml"
fi
python -m pip freeze > environment.txt
if [[ $action == run && $mode == efficiency ]]; then
  if [[ ! -f "$verify/run.py" ]]; then echo "Missing $verify/run.py; set UP_VERIFY_ROOT or run prepare $task" >&2; exit 1; fi
  python - "$up/configs/benchmarks/efficiency.yaml" "$cfg" "$PLATFORM" <<'PY'
import sys
from pathlib import Path
import yaml

profile, recipe, platform = sys.argv[1:]
job = yaml.safe_load(Path(profile).read_text())
mounts = {p.name: str(p.resolve(strict=True)) for p in Path.cwd().iterdir() if p.is_symlink()}
job.update(recipe=recipe, platform=platform, output=".", mounts=mounts)
Path("experiment.yaml").write_text(yaml.safe_dump(job, sort_keys=False))
PY
  python "$verify/run.py" experiment.yaml --up-root "$up" 2>&1 | tee train.log
  results=(efficiency-*/efficiency.json)
  [[ ${#results[@]} == 1 && -s ${results[0]} ]]
  ln -s "${results[0]}" efficiency.json
  echo "Efficiency: $run/efficiency.json"
  exit 0
fi
if [[ $action == run ]]; then
  bash "$up/scripts/train.sh" 4 "$cfg" --opts runtime.platform "$PLATFORM" \
    saver.save_dir "$run/outputs/checkpoints" saver.results_dir "$run/outputs/results" 2>&1 | tee train.log
  best="$run/outputs/checkpoints/ckpt_best.pth"
  test -s "$best"
fi
export UP_FAIR_OUTPUT_ROOT="$run/eval"
bash "$up/scripts/evaluate.sh" 4 "$cfg" --opts runtime.platform "$PLATFORM" \
  saver.auto_resume false saver.resume_model "$best" \
  saver.save_dir "$run/eval/checkpoints" saver.results_dir "$run/eval/results" 2>&1 | tee eval.log
if [[ $task == yolo26-det && $PLATFORM == nvidia ]]; then
  python "$work/src/score_coco.py" --annotations "$COCO_ROOT/annotations/instances_val2017.json" \
    --predictions "$run/eval/results/predictions.json" | tee offline-ap.log
fi
